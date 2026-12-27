// SPDX-License-Identifier: GPL-3.0-or-later
//
// Two passes around an upscaler, on the same list: before it, motion vectors that say what has just been uncovered (SrUncover.hlsl), behind it the
// picture without trails and blinking dots (SrSteady.hlsl).
#include "Upscaler.h"

#include "XemfgSrSteady.h"
#include "XemfgSrUncover.h"

#include <wrl/client.h>

#include <cstdio>
#include <initializer_list>
#include <utility>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr UINT kSrvs = 5u, kUavs = 2u, kTable = kSrvs + kUavs, kPasses = 2u, kRing = 16u; // kRing: calls until a table is written again
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

struct Uncover
{
	uint32_t size[2];
	float scale[2], nearPlane, farPlane;
	uint32_t inverted, restart;
};
struct Steady
{
	uint32_t outSize[2], size[2];
	float scale[2], share;
	uint32_t trails, linearLight, inverted, restart, unused;
	float jitter[2];
};
constexpr UINT kConstants = 14u;
static_assert(sizeof(Uncover) <= kConstants * 4u && sizeof(Steady) == kConstants * 4u);

class Steadier final : public SrSteadier
{
public:
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(u.output.resource)->GetDesc();
		return d.Width == made.Width && d.Height == made.Height && d.Format == made.Format && u.renderWidth <= mostWidth && u.renderHeight <= mostHeight;
	}

	bool Open(ID3D12Device* d, const OptiUpscale& first, std::string& why)
	{
		device = d;
		made = static_cast<ID3D12Resource*>(first.output.resource)->GetDesc();
		// The game may draw another size in every frame: there is room for all up to the output's
		mostWidth = (std::max)(static_cast<uint32_t>(made.Width), first.renderWidth);
		mostHeight = (std::max)(made.Height, first.renderHeight);
		const auto serialize = reinterpret_cast<decltype(&D3D12SerializeRootSignature)>(GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12SerializeRootSignature"));
		D3D12_DESCRIPTOR_RANGE ranges[2]{ { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kSrvs, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kUavs, 0, 0, kSrvs } };
		D3D12_ROOT_PARAMETER params[2]{};
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		params[0].Constants = { 0, 0, kConstants };
		params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[1].DescriptorTable = { 2u, ranges };
		D3D12_STATIC_SAMPLER_DESC sampler{};
		sampler.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
		sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		sampler.MaxLOD = D3D12_FLOAT32_MAX;
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, error;
		HRESULT hr = serialize ? serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error) : E_NOINTERFACE;
		if (SUCCEEDED(hr)) hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root.Get();
		p.CS = { g_XemfgSrUncover, sizeof(g_XemfgSrUncover) };
		if (SUCCEEDED(hr)) hr = device->CreateComputePipelineState(&p, IID_PPV_ARGS(&uncover));
		p.CS = { g_XemfgSrSteady, sizeof(g_XemfgSrSteady) };
		if (SUCCEEDED(hr)) hr = device->CreateComputePipelineState(&p, IID_PPV_ARGS(&steady));
		D3D12_DESCRIPTOR_HEAP_DESC h{};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		h.NumDescriptors = kTable * kPasses * kRing;
		h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (SUCCEEDED(hr)) hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap));
		const DXGI_FORMAT picture = ViewFormat(made.Format);
		const auto texture = [&](UINT64 w, UINT tall, DXGI_FORMAT f, ComPtr<ID3D12Resource>& out) {
			if (SUCCEEDED(hr))
				hr = MakeResource(device, TextureDesc(static_cast<uint32_t>(w), tall, f, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT,
					D3D12_HEAP_FLAG_NONE, kRead, out);
		};
		texture(made.Width, made.Height, picture, copy);
		texture(mostWidth, mostHeight, DXGI_FORMAT_R32G32_FLOAT, motion);
		for (int i = 0; i < 2; ++i)
		{
			texture(made.Width, made.Height, picture, pictures[i]);
			texture(mostWidth, mostHeight, DXGI_FORMAT_R32_FLOAT, depths[i]);
		}
		if (SUCCEEDED(hr))
			return true;
		char text[96];
		std::snprintf(text, sizeof(text), "what it needs couldn't be made (0x%08lx)", static_cast<unsigned long>(hr));
		why = text;
		return false;
	}

	void Before(OptiUpscale& u) override
	{
		auto* const list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
		Borrowed theirs;
		ID3D12Resource* const depth = theirs.Take(u.depth, kRead);
		ID3D12Resource* const vectors = theirs.Take(u.motion, kRead);
		theirs.Begin(list);
		D3D12_RESOURCE_BARRIER b[2] = { Transition(motion.Get(), kRead, kWrite), Transition(depths[turn & 1u].Get(), kRead, kWrite) };
		list->ResourceBarrier(2, b);
		const uint32_t width = u.renderWidth, height = u.renderHeight;
		hasDepth = hasDepth && width == depthWidth && height == depthHeight;
		depthWidth = width;
		depthHeight = height;
		// Where 1 is near the scene feed has the two planes the other way round
		const Uncover c{ { width, height }, { u.motionScaleX, u.motionScaleY }, (std::min)(u.cameraNear, u.cameraFar), (std::max)(u.cameraNear, u.cameraFar), (u.flags & OptiUpscale_InvertedDepth) ? 1u : 0u,
			!hasDepth || (u.flags & OptiUpscale_Reset) ? 1u : 0u };
		Pass(list, uncover.Get(), 0u, &c, sizeof(c), { depth, vectors, depths[(turn & 1u) ^ 1u].Get() }, { motion.Get(), depths[turn & 1u].Get() }, width, height);
		for (auto& t : b)
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
		list->ResourceBarrier(2, b);
		theirs.End(list);
		keptDepth = true;
		u.motion = { motion.Get(), static_cast<uint32_t>(kRead), width, height };
	}

	void Behind(const OptiUpscale& u, bool trails, float share) override
	{
		auto* const list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
		Borrowed theirs;
		ID3D12Resource* const color = theirs.Take(u.color, kRead);
		ID3D12Resource* const depth = theirs.Take(u.depth, kRead);
		ID3D12Resource* const vectors = theirs.Take(u.motion, kRead);
		ID3D12Resource* const output = theirs.Take(u.output, D3D12_RESOURCE_STATE_COPY_SOURCE);
		theirs.Begin(list);
		ID3D12Resource* const now = pictures[turn & 1u].Get();
		D3D12_RESOURCE_BARRIER b[3] = { Transition(copy.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST), {}, {} };
		list->ResourceBarrier(1, b);
		D3D12_TEXTURE_COPY_LOCATION to{}, from{};
		to.pResource = copy.Get();
		from.pResource = output;
		list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		b[0] = Transition(copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		b[1] = Transition(output, D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite);
		b[2] = Transition(now, kRead, kWrite);
		list->ResourceBarrier(3, b);
		const Steady c{ { u.output.width, u.output.height }, { u.renderWidth, u.renderHeight }, { u.motionScaleX, u.motionScaleY }, share, trails ? 1u : 0u,
			(u.flags & OptiUpscale_Hdr) || Float(ViewFormat(made.Format)) ? 1u : 0u, (u.flags & OptiUpscale_InvertedDepth) ? 1u : 0u,
			// Vectors that have the camera's jitter in them are off by less than a pixel, which is too much to mix with the picture before
			!hasPicture || (u.flags & (OptiUpscale_Reset | OptiUpscale_JitteredMV)) ? 1u : 0u, 0u, { u.jitterX, u.jitterY } };
		Pass(list, steady.Get(), 1u, &c, sizeof(c), { copy.Get(), pictures[(turn & 1u) ^ 1u].Get(), color, depth, vectors }, { output, now }, u.output.width,
			u.output.height);
		b[0] = Transition(output, kWrite, D3D12_RESOURCE_STATE_COPY_SOURCE);
		b[1] = Transition(now, kWrite, kRead);
		list->ResourceBarrier(2, b);
		theirs.End(list);
		hasPicture = share > 0.0f;
	}

	void Next() noexcept override
	{
		++turn;
		hasDepth = std::exchange(keptDepth, false);
	}

private:
	void Pass(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso, UINT pass, const void* constants, size_t bytes, std::initializer_list<ID3D12Resource*> read,
		std::initializer_list<ID3D12Resource*> write, UINT w, UINT h) noexcept
	{
		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV), first = (turn % kRing * kPasses + pass) * kTable;
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(first) * step;
		gpu.ptr += static_cast<UINT64>(first) * step;
		for (UINT i = 0u; i < kSrvs; ++i)
		{
			ID3D12Resource* const r = i < read.size() ? read.begin()[i] : nullptr;
			D3D12_SHADER_RESOURCE_VIEW_DESC s{};
			s.Format = r ? ViewFormat(r->GetDesc().Format) : DXGI_FORMAT_R8G8B8A8_UNORM;
			s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			s.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(r, &s, cpu);
			cpu.ptr += step;
		}
		for (ID3D12Resource* const r : write)
		{
			D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
			v.Format = ViewFormat(r->GetDesc().Format);
			v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
			device->CreateUnorderedAccessView(r, nullptr, &v, cpu);
			cpu.ptr += step;
		}
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		list->SetComputeRootSignature(root.Get());
		list->SetPipelineState(pso);
		list->SetComputeRoot32BitConstants(0, static_cast<UINT>(bytes / 4u), constants, 0);
		list->SetComputeRootDescriptorTable(1, gpu);
		list->Dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
	}

	ID3D12Device* device = nullptr;
	D3D12_RESOURCE_DESC made{};
	uint32_t mostWidth = 0u, mostHeight = 0u, depthWidth = 0u, depthHeight = 0u;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> uncover, steady;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12Resource> copy, motion, pictures[2], depths[2];
	UINT turn = 0u;
	bool keptDepth = false, hasDepth = false, hasPicture = false; // of this picture; of the one before
};
} // namespace

std::unique_ptr<SrSteadier> MakeSteadier(ID3D12Device* device, const OptiUpscale& first, std::string& why)
{
	auto s = std::make_unique<Steadier>();
	return s->Open(device, first, why) ? std::move(s) : nullptr;
}

} // namespace xemfg_standalone
