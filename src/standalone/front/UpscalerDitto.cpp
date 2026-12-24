// SPDX-License-Identifier: GPL-3.0-or-later
//
// DittoSR's upscaler (third_party/dittosr, Vancete, MIT) on a command list of someone else's: convert and motion at the picture's size, then
// the upscale at the output's. The order of the passes and what each reads follows its src/dittosr_dx11.cpp.

#include "Upscaler.h"

#include "../Dx12.h"
#include "../../../third_party/dittosr/constants.h"

#include "XemfgDittoConvert.h"
#include "XemfgDittoMotion.h"
#include "XemfgDittoUpscale.h"
#include "XemfgDittoUpscaleNative.h"

#include <wrl/client.h>

#include <cstdio>
#include <cstring>
#include <initializer_list>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr UINT kSrvs = 11u, kUavs = 5u, kTable = kSrvs + kUavs, kPasses = 3u, kRing = 16u; // kRing: calls until a table is written again
// A buffer has them, not the root signature: ReShade's add-ons put their own constants into every root signature of the game's, and a long one
// then goes over the limit of 64 values
constexpr UINT kConstants = (sizeof(DittoConstants) + 255u) & ~255u;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// The formats that a view can't have
DXGI_FORMAT ViewFormat(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT: return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT: return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM: return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R16G16_TYPELESS: return DXGI_FORMAT_R16G16_FLOAT;
	case DXGI_FORMAT_R32G32_TYPELESS: return DXGI_FORMAT_R32G32_FLOAT;
	case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_B8G8R8X8_TYPELESS: return DXGI_FORMAT_B8G8R8X8_UNORM;
	default: return f;
	}
}

// Pictures without the HDR flag that hold more than 0 to 1 all the same
bool Float(DXGI_FORMAT f) noexcept
{
	return f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R11G11B10_FLOAT || f == DXGI_FORMAT_R32G32B32A32_FLOAT || f == DXGI_FORMAT_R32G32B32_FLOAT;
}

// What DittoSR's ditto_fill_constants reads of a frame
struct Frame
{
	uint32_t rw, rh, ow, oh;
	float jitX, jitY, mvToUv[2], mvRes[2];
	bool jitteredMv, depthInverted, hdr;
	float exposureMul = 1.0f, preExposure, reactiveMul = 1.0f, metersPerUnit = 0.0f, zNear = 0.0f;
};

class DittoSr final : public SrBackend
{
public:
	const char* Name() const noexcept override { return "DittoSR"; }
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		return u.renderWidth == rw && u.renderHeight == rh && u.output.width == ow && u.output.height == oh;
	}

	bool Open(ID3D12Device* d, const OptiUpscale& first, std::string& why)
	{
		device = d;
		rw = first.renderWidth;
		rh = first.renderHeight;
		ow = first.output.width;
		oh = first.output.height;
		HRESULT hr = Pipelines();
		if (FAILED(hr))
			return Failed("the pipelines", hr, why);
		D3D12_FEATURE_DATA_FORMAT_SUPPORT store{ DXGI_FORMAT_R10G10B10A2_UNORM };
		if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &store, sizeof(store))) || !(store.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
			settings.history10 = 0;
		const DXGI_FORMAT past = settings.history10 ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R16G16B16A16_FLOAT;
		for (int i = 0; i < 2 && SUCCEEDED(hr); ++i)
		{
			hr = Make(motion[i], rw, rh, DXGI_FORMAT_R16G16B16A16_FLOAT);
			if (SUCCEEDED(hr)) hr = Make(checks[i], rw, rh, DXGI_FORMAT_R8G8B8A8_UNORM);
			if (SUCCEEDED(hr)) hr = Make(history[i], ow, oh, past);
			if (SUCCEEDED(hr)) hr = Make(stable[i], ow, oh, DXGI_FORMAT_R8G8_UNORM);
			if (SUCCEEDED(hr)) hr = Make(moments[i], ow, oh, DXGI_FORMAT_R16G16_FLOAT);
			if (SUCCEEDED(hr)) hr = Make(exposure[i], 1u, 1u, DXGI_FORMAT_R32_FLOAT);
		}
		if (SUCCEEDED(hr)) hr = Make(change, 1u, 1u, DXGI_FORMAT_R16_FLOAT);
		if (FAILED(hr))
			return Failed("its textures", hr, why);
		D3D12_DESCRIPTOR_HEAP_DESC h{};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		h.NumDescriptors = kTable * kPasses * kRing;
		h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap));
		if (FAILED(hr))
			return Failed("a descriptor heap", hr, why);
		step = device->GetDescriptorHandleIncrementSize(h.Type);
		D3D12_HEAP_PROPERTIES where{};
		where.Type = D3D12_HEAP_TYPE_UPLOAD;
		D3D12_RESOURCE_DESC b{};
		b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		b.Width = kConstants * kRing;
		b.Height = b.DepthOrArraySize = b.MipLevels = 1;
		b.SampleDesc.Count = 1;
		b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		const D3D12_RANGE none{};
		hr = device->CreateCommittedResource(&where, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&constants));
		if (SUCCEEDED(hr)) hr = constants->Map(0, &none, reinterpret_cast<void**>(&written));
		if (FAILED(hr))
			return Failed("a buffer", hr, why);
		return true;
	}

	uint32_t Record(const OptiUpscale& u, std::string& why) override
	{
		auto* const list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
		auto* const color = static_cast<ID3D12Resource*>(u.color.resource);
		auto* const depth = static_cast<ID3D12Resource*>(u.depth.resource);
		auto* const vectors = static_cast<ID3D12Resource*>(u.motion.resource);
		auto* const output = static_cast<ID3D12Resource*>(u.output.resource);
		if (!(output->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
		{
			why = "the output can't be written to";
			return OptiUpscaleResult_Failed;
		}

		Frame f{ rw, rh, ow, oh, u.jitterX, u.jitterY };
		f.mvToUv[0] = u.motionScaleX / static_cast<float>(rw);
		f.mvToUv[1] = u.motionScaleY / static_cast<float>(rh);
		f.mvRes[0] = static_cast<float>(rw);
		f.mvRes[1] = static_cast<float>(rh);
		f.jitteredMv = (u.flags & OptiUpscale_JitteredMV) != 0u;
		f.depthInverted = (u.flags & OptiUpscale_InvertedDepth) != 0u;
		f.hdr = (u.flags & OptiUpscale_Hdr) != 0u || Float(color->GetDesc().Format);
		f.preExposure = u.preExposure;
		const bool measures = f.hdr && (u.flags & OptiUpscale_AutoExposure) != 0u && rw >= 16u;
		const bool given = !measures && u.exposure.resource != nullptr;
		DittoConstants k;
		ditto_fill_constants(k, settings, f, frames == 0u || (u.flags & OptiUpscale_Reset) != 0u, given || measures, false, settings.history10 != 0, jitterBefore);
		k.autoExposure = measures ? 1.0f : 0.0f;

		// The caller's textures, and back again below
		D3D12_RESOURCE_BARRIER theirs[5]{};
		UINT count = 0u;
		const auto borrow = [&](const OptiFgTexture& t, D3D12_RESOURCE_STATES state) {
			const auto now = static_cast<D3D12_RESOURCE_STATES>(t.state);
			if (t.resource && (now & state) != state)
				theirs[count++] = Transition(static_cast<ID3D12Resource*>(t.resource), now, state);
		};
		borrow(u.color, kRead);
		borrow(u.depth, kRead);
		borrow(u.motion, kRead);
		if (given)
			borrow(u.exposure, kRead);
		borrow(u.output, kWrite);
		if (count != 0u)
			list->ResourceBarrier(count, theirs);

		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		list->SetComputeRootSignature(root.Get());
		const UINT at = static_cast<UINT>(frames % kRing) * kConstants;
		std::memcpy(written + at, &k, sizeof(k));
		list->SetComputeRootConstantBufferView(0, constants->GetGPUVirtualAddress() + at);

		const uint32_t now = static_cast<uint32_t>(frames & 1u), last = now ^ 1u;
		ID3D12Resource* const lightNow = measures ? exposure[now].r.Get() : given ? static_cast<ID3D12Resource*>(u.exposure.resource) : nullptr;
		Need(list, { &motion[now], &change, &exposure[now] }, kWrite);
		Need(list, { &history[last], &exposure[last] }, kRead);
		Pass(list, 0u, convert.Get(), { depth, vectors, color, history[last].r.Get(), nullptr, measures ? exposure[last].r.Get() : lightNow },
			{ motion[now].r.Get(), change.r.Get(), measures ? exposure[now].r.Get() : nullptr }, (rw + 7u) / 8u, (rh + 7u) / 8u + 1u);

		Need(list, { &motion[now], &motion[last], &change, &exposure[now], &checks[last] }, kRead);
		Need(list, { &checks[now] }, kWrite);
		const bool native = rw == ow && rh == oh; // the motion pass is in the upscale then
		if (!native)
		{
			Pass(list, 1u, check.Get(), { checks[last].r.Get(), motion[now].r.Get(), color, motion[last].r.Get(), nullptr, lightNow }, { checks[now].r.Get() }, (rw + 7u) / 8u,
				(rh + 7u) / 8u);
			Need(list, { &checks[now] }, kRead);
		}
		Need(list, { &stable[last], &moments[last] }, kRead);
		Need(list, { &history[now], &stable[now], &moments[now] }, kWrite);
		Pass(list, 2u, native ? upscaleNative.Get() : upscale.Get(),
			{ history[last].r.Get(), motion[now].r.Get(), color, native ? nullptr : checks[now].r.Get(), change.r.Get(), lightNow, nullptr, stable[last].r.Get(),
				native ? checks[last].r.Get() : nullptr, native ? motion[last].r.Get() : nullptr, moments[last].r.Get() },
			{ history[now].r.Get(), output, stable[now].r.Get(), native ? checks[now].r.Get() : nullptr, moments[now].r.Get() }, (ow + 15u) / 16u, (oh + 7u) / 8u);

		for (UINT i = 0u; i < count; ++i)
			std::swap(theirs[i].Transition.StateBefore, theirs[i].Transition.StateAfter);
		if (count != 0u)
			list->ResourceBarrier(count, theirs);
		++frames;
		return OptiUpscaleResult_Evaluated;
	}

private:
	struct Tex
	{
		ComPtr<ID3D12Resource> r;
		D3D12_RESOURCE_STATES state = kWrite;
	};

	static bool Failed(const char* what, HRESULT hr, std::string& why)
	{
		char text[96];
		std::snprintf(text, sizeof(text), "%s couldn't be made (0x%08lx)", what, static_cast<unsigned long>(hr));
		why = text;
		return false;
	}

	HRESULT Pipelines() noexcept
	{
		const auto serialize = reinterpret_cast<decltype(&D3D12SerializeRootSignature)>(GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12SerializeRootSignature"));
		if (!serialize)
			return E_NOINTERFACE;
		D3D12_DESCRIPTOR_RANGE ranges[2]{ { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kSrvs, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kUavs, 0, 0, kSrvs } };
		D3D12_ROOT_PARAMETER params[2]{};
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
		params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[1].DescriptorTable = { 2u, ranges };
		D3D12_STATIC_SAMPLER_DESC sampler{};
		sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
		sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		sampler.MaxLOD = D3D12_FLOAT32_MAX;
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, error;
		HRESULT hr = serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error);
		if (SUCCEEDED(hr))
			hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
		const auto make = [&](const void* code, size_t bytes, ComPtr<ID3D12PipelineState>& out) {
			D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
			d.pRootSignature = root.Get();
			d.CS = { code, bytes };
			if (SUCCEEDED(hr))
				hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&out));
		};
		make(g_XemfgDittoConvert, sizeof(g_XemfgDittoConvert), convert);
		make(g_XemfgDittoMotion, sizeof(g_XemfgDittoMotion), check);
		make(g_XemfgDittoUpscale, sizeof(g_XemfgDittoUpscale), upscale);
		make(g_XemfgDittoUpscaleNative, sizeof(g_XemfgDittoUpscaleNative), upscaleNative);
		return hr;
	}

	HRESULT Make(Tex& t, uint32_t w, uint32_t h, DXGI_FORMAT format) noexcept
	{
		D3D12_HEAP_PROPERTIES where{};
		where.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = w;
		d.Height = h;
		d.DepthOrArraySize = d.MipLevels = 1;
		d.Format = format;
		d.SampleDesc.Count = 1;
		d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		t.state = kWrite;
		return device->CreateCommittedResource(&where, D3D12_HEAP_FLAG_NONE, &d, t.state, nullptr, IID_PPV_ARGS(&t.r));
	}

	static void Need(ID3D12GraphicsCommandList* list, std::initializer_list<Tex*> textures, D3D12_RESOURCE_STATES state) noexcept
	{
		D3D12_RESOURCE_BARRIER b[8]{};
		UINT n = 0u;
		for (Tex* const t : textures)
			if (t->state != state)
			{
				b[n++] = Transition(t->r.Get(), t->state, state);
				t->state = state;
			}
		if (n != 0u)
			list->ResourceBarrier(n, b);
	}

	void Pass(ID3D12GraphicsCommandList* list, UINT pass, ID3D12PipelineState* pso, std::initializer_list<ID3D12Resource*> in, std::initializer_list<ID3D12Resource*> out, UINT x,
		UINT y) noexcept
	{
		const UINT at = (static_cast<UINT>(frames % kRing) * kPasses + pass) * kTable;
		const auto place = [&](UINT i) {
			D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
			h.ptr += static_cast<SIZE_T>(at + i) * step;
			return h;
		};
		for (UINT i = 0u; i < kSrvs; ++i)
		{
			ID3D12Resource* const r = i < in.size() ? in.begin()[i] : nullptr;
			D3D12_SHADER_RESOURCE_VIEW_DESC s{};
			s.Format = r ? ViewFormat(r->GetDesc().Format) : DXGI_FORMAT_R8G8B8A8_UNORM;
			s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			s.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(r, &s, place(i));
		}
		for (UINT i = 0u; i < kUavs; ++i)
		{
			ID3D12Resource* const r = i < out.size() ? out.begin()[i] : nullptr;
			D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
			v.Format = r ? ViewFormat(r->GetDesc().Format) : DXGI_FORMAT_R8G8B8A8_UNORM;
			v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
			device->CreateUnorderedAccessView(r, nullptr, &v, place(kSrvs + i));
		}
		D3D12_GPU_DESCRIPTOR_HANDLE table = heap->GetGPUDescriptorHandleForHeapStart();
		table.ptr += static_cast<UINT64>(at) * step;
		list->SetComputeRootDescriptorTable(1, table);
		list->SetPipelineState(pso);
		list->Dispatch(x, y, 1u);
	}

	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> convert, check, upscale, upscaleNative;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12Resource> constants;
	uint8_t* written = nullptr; // constants, for the CPU
	UINT step = 0u;
	DittoSettings settings;
	// Of this frame and the last one: motion and nearness, the motion pass's checks, what is shown, how settled it is, its brightness
	Tex motion[2], checks[2], history[2], stable[2], moments[2], exposure[2], change;
	uint32_t rw = 0u, rh = 0u, ow = 0u, oh = 0u;
	float jitterBefore[2]{};
	uint64_t frames = 0u;
};
} // namespace

std::unique_ptr<SrBackend> MakeDittoSr(ID3D12Device* device, const OptiUpscale& first, std::string& why)
{
	auto made = std::make_unique<DittoSr>();
	return made->Open(device, first, why) ? std::move(made) : nullptr;
}

} // namespace xemfg_standalone
