// SPDX-License-Identifier: GPL-3.0-or-later
//
// FSR 1's sharpening behind an upscaler, on the same list: a copy of its picture is read and the sharper one is written over it.
#include "Upscaler.h"

#include "../Dx12.h"

#include "XemfgSrSharpen.h"

#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr UINT kRing = 16u; // calls until a table is written again
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

DXGI_FORMAT ViewFormat(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
	case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
	default: return f;
	}
}
bool Float(DXGI_FORMAT f) noexcept { return f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R11G11B10_FLOAT || f == DXGI_FORMAT_R32G32B32A32_FLOAT; }

class Rcas final : public SrSharpener
{
public:
	const char* Name() const noexcept override { return "RCAS"; }
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		const D3D12_RESOURCE_DESC d = static_cast<ID3D12Resource*>(u.output.resource)->GetDesc();
		return d.Width == made.Width && d.Height == made.Height && d.Format == made.Format;
	}
	void Strength(float share) noexcept override { strength = std::clamp(share, 0.0f, 1.0f); }

	bool Open(ID3D12Device* d, const OptiUpscale& first, std::string& why)
	{
		device = d;
		made = static_cast<ID3D12Resource*>(first.output.resource)->GetDesc();
		const auto serialize = reinterpret_cast<decltype(&D3D12SerializeRootSignature)>(GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12SerializeRootSignature"));
		D3D12_DESCRIPTOR_RANGE ranges[2]{ { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1u, 0, 0, 0 }, { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1u, 0, 0, 1u } };
		D3D12_ROOT_PARAMETER params[2]{};
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		params[0].Constants = { 0, 0, sizeof(Constants) / 4u };
		params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[1].DescriptorTable = { 2u, ranges };
		const D3D12_ROOT_SIGNATURE_DESC desc{ 2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, error;
		HRESULT hr = serialize ? serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error) : E_NOINTERFACE;
		if (SUCCEEDED(hr)) hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root.Get();
		p.CS = { g_XemfgSrSharpen, sizeof(g_XemfgSrSharpen) };
		if (SUCCEEDED(hr)) hr = device->CreateComputePipelineState(&p, IID_PPV_ARGS(&pso));
		D3D12_DESCRIPTOR_HEAP_DESC h{};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		h.NumDescriptors = 2u * kRing;
		h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (SUCCEEDED(hr)) hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap));
		D3D12_HEAP_PROPERTIES where{};
		where.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC c = made;
		c.Alignment = 0u;
		c.MipLevels = c.DepthOrArraySize = 1u;
		c.Flags = D3D12_RESOURCE_FLAG_NONE;
		if (SUCCEEDED(hr)) hr = device->CreateCommittedResource(&where, D3D12_HEAP_FLAG_NONE, &c, kRead, nullptr, IID_PPV_ARGS(&copy));
		if (SUCCEEDED(hr))
			return true;
		char text[96];
		std::snprintf(text, sizeof(text), "what it needs couldn't be made (0x%08lx)", static_cast<unsigned long>(hr));
		why = text;
		return false;
	}

	uint32_t Record(const OptiUpscale& u, std::string&) override
	{
		auto* const list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
		auto* const picture = static_cast<ID3D12Resource*>(u.output.resource);
		const auto state = static_cast<D3D12_RESOURCE_STATES>(u.output.state);
		D3D12_RESOURCE_BARRIER b[2]{ Transition(copy.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST), Transition(picture, state, D3D12_RESOURCE_STATE_COPY_SOURCE) };
		list->ResourceBarrier(state == D3D12_RESOURCE_STATE_COPY_SOURCE ? 1u : 2u, b);
		D3D12_TEXTURE_COPY_LOCATION to{}, from{};
		to.pResource = copy.Get();
		from.pResource = picture;
		list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		b[0] = Transition(copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		b[1] = Transition(picture, D3D12_RESOURCE_STATE_COPY_SOURCE, kWrite);
		list->ResourceBarrier(2, b);

		const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(turn) * 2u * step;
		gpu.ptr += static_cast<UINT64>(turn) * 2u * step;
		turn = (turn + 1u) % kRing;
		D3D12_SHADER_RESOURCE_VIEW_DESC s{};
		s.Format = ViewFormat(made.Format);
		s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		s.Texture2D.MipLevels = 1;
		device->CreateShaderResourceView(copy.Get(), &s, cpu);
		cpu.ptr += step;
		D3D12_UNORDERED_ACCESS_VIEW_DESC v{};
		v.Format = s.Format;
		v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
		device->CreateUnorderedAccessView(picture, nullptr, &v, cpu);

		// FsrRcasCon of third_party/fsr1/ffx_fsr1.h, with 0 to 1 as the host's own Sharpness has it
		Constants c{};
		c.size[0] = u.output.width;
		c.size[1] = u.output.height;
		c.linearLight = (u.flags & OptiUpscale_Hdr) || Float(s.Format) ? 1u : 0u;
		const float con = std::exp2f(-2.0f * (1.0f - strength));
		std::memcpy(&c.rcas[0], &con, sizeof(con));
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		list->SetComputeRootSignature(root.Get());
		list->SetPipelineState(pso.Get());
		list->SetComputeRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
		list->SetComputeRootDescriptorTable(1, gpu);
		list->Dispatch((c.size[0] + 7u) / 8u, (c.size[1] + 7u) / 8u, 1u);
		if (state != kWrite)
		{
			b[0] = Transition(picture, kWrite, state);
			list->ResourceBarrier(1, b);
		}
		else
		{
			b[0] = {}; // the game may read it without a barrier of its own from here
			b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
			b[0].UAV.pResource = picture;
			list->ResourceBarrier(1, b);
		}
		return OptiUpscaleResult_Evaluated;
	}

private:
	struct Constants // of SrSharpen.hlsl
	{
		uint32_t rcas[4], size[2], linearLight, unused;
	};
	static_assert(sizeof(Constants) == 32u);
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> pso;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12Resource> copy;
	D3D12_RESOURCE_DESC made{};
	float strength = 0.0f;
	uint32_t turn = 0u;
};
} // namespace

std::unique_ptr<SrSharpener> MakeSharpener(ID3D12Device* device, const OptiUpscale& first, std::string& why)
{
	auto made = std::make_unique<Rcas>();
	return made->Open(device, first, why) ? std::move(made) : nullptr;
}

} // namespace xemfg_standalone
