#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the host's files need of Direct3D 12 in more than one place.

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

namespace xemfg_standalone
{

inline D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) noexcept
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = r;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = from;
	b.Transition.StateAfter = to;
	return b;
}

// Constants in b0, one table with the views and a sampler that is linear and stops at the edges. constants = 0: they come from memory instead, as a root CBV
inline HRESULT MakeRootSignature(ID3D12Device* device, uint32_t constants, uint32_t srvs, uint32_t uavs, Microsoft::WRL::ComPtr<ID3D12RootSignature>& out) noexcept
{
	D3D12_DESCRIPTOR_RANGE ranges[2]{};
	ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, srvs, 0, 0, 0 };
	ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, uavs, 0, 0, srvs };
	D3D12_ROOT_PARAMETER params[2]{};
	params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	params[0].Constants = { 0, 0, constants };
	if (constants == 0u)
	{
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
		params[0].Descriptor = { 0, 0 };
	}
	params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	params[1].DescriptorTable = { uavs != 0u ? 2u : 1u, ranges };
	D3D12_STATIC_SAMPLER_DESC sampler{};
	sampler.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
	sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	sampler.MaxLOD = D3D12_FLOAT32_MAX;
	D3D12_ROOT_SIGNATURE_DESC desc{ 2, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE };
	Microsoft::WRL::ComPtr<ID3DBlob> blob, error;
	const HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error);
	return FAILED(hr) ? hr : device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(out.ReleaseAndGetAddressOf()));
}

// The triangle of ShowVs.hlsl over all of a target
inline HRESULT MakeDrawPipeline(ID3D12Device* device, ID3D12RootSignature* root, D3D12_SHADER_BYTECODE vs, D3D12_SHADER_BYTECODE ps, DXGI_FORMAT format,
	Microsoft::WRL::ComPtr<ID3D12PipelineState>& out) noexcept
{
	D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
	d.pRootSignature = root;
	d.VS = vs;
	d.PS = ps;
	d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
	d.SampleMask = UINT_MAX;
	d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
	d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
	d.RasterizerState.DepthClipEnable = TRUE;
	d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
	d.NumRenderTargets = 1;
	d.RTVFormats[0] = format;
	d.SampleDesc.Count = 1;
	return device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(out.ReleaseAndGetAddressOf()));
}

inline D3D12_RESOURCE_DESC TextureDesc(uint32_t w, uint32_t h, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags) noexcept
{
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	d.Width = w;
	d.Height = h;
	d.DepthOrArraySize = 1;
	d.MipLevels = 1;
	d.Format = format;
	d.SampleDesc.Count = 1;
	d.Flags = flags;
	return d;
}

inline D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes, D3D12_RESOURCE_FLAGS flags) noexcept
{
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	d.Width = bytes;
	d.Height = d.DepthOrArraySize = d.MipLevels = 1;
	d.SampleDesc.Count = 1;
	d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	d.Flags = flags;
	return d;
}

inline HRESULT MakeResource(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, D3D12_HEAP_TYPE type, D3D12_HEAP_FLAGS flags, D3D12_RESOURCE_STATES state,
	Microsoft::WRL::ComPtr<ID3D12Resource>& out) noexcept
{
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = type;
	return device->CreateCommittedResource(&heap, flags, &desc, state, nullptr, IID_PPV_ARGS(out.ReleaseAndGetAddressOf()));
}

} // namespace xemfg_standalone
