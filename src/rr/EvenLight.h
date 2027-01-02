#pragma once
// SPDX-License-Identifier: GPL-3.0-only
//
// For ray reconstruction: light that wanders slowly over a surface is evened out before the network sees it. A path tracer's noise that is wider than
// a few pixels, or that stays for a few frames, looks like light to the network and comes through as slow flicker. After the idea of the pass "even"
// of VIPT (GPL-3.0, larp-gpu); the code is this mod's own.
//
// The picture without its albedo is averaged over cells of 8x8 pixels, on one surface each. A cell is compared with itself in up to 14 frames before,
// found by the game's motion vectors, and scaled to what it had there, by 0.4 to 2.5. When the light really changes, which 5x5 cells have to show in
// two frames one after the other, the cell starts anew: by a quarter, or by less where those cells agree with each other, as under a shadow that goes by.
// What shines by itself, and clear reflections, are left as they are.
#include "RrHost.h"
#include "RrShaders.h"

#include "../D3DCompilerLoader.h"
#include "../HudShaderCache.h"

#include <Windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <cstdint>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace rr
{

class EvenLight
{
public:
	struct Part
	{
		ID3D12Resource* of = nullptr;
		uint32_t x = 0u, y = 0u; // where its part begins
	};
	struct Frame
	{
		Part color, depth, motion, normals, roughness, diffuse, specular; // all of them read by a compute shader
		uint32_t width = 0u, height = 0u;
		float toPixels[2]{ 1.0f, 1.0f }; // what motion is times this: pixels to where it was
		float exposure = 1.0f;           // the picture was multiplied by it
		bool anew = false, hardwareDepth = true, inverted = true, packedRoughness = false;
	};

	static constexpr uint32_t kSteps = 3u;
	// What all of a device's share. A driver that hasn't seen the shaders yet takes long with them, so it isn't for the game's thread
	struct Shaders
	{
		Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
		Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline[kSteps];
		bool Make(ID3D12Device* device, std::string& why);
	};

	bool Make(ID3D12Device* device, const Shaders& made, uint32_t width, uint32_t height, std::string& why)
	{
		shaders = made;
		const D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots * (kReads + kWrites), D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
		if (FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))))
			return why = "out of memory", false;
		step = device->GetDescriptorHandleIncrementSize(hd.Type);
		return Textures(device, width, height, why);
	}
	// For larger pictures. What is known of the light goes on. old: what the graphics card may still be at
	bool Grow(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height, std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>>& old, std::string& why)
	{
		const Texture held = pictures & 1u ? HeldB : HeldA; // what the next one compares with
		const Microsoft::WRL::ComPtr<ID3D12Resource> before = texture[held];
		for (auto& t : texture)
			old.push_back(std::move(t));
		if (!Textures(device, width, height, why))
			return false;
		if (!knows)
			return true;
		const auto go = [&](ID3D12Resource* of, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
			D3D12_RESOURCE_BARRIER b{};
			b.Transition = { of, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
			list->ResourceBarrier(1u, &b);
		};
		ID3D12Resource *const from = before.Get(), *const to = texture[held].Get();
		go(from, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE);
		go(to, kRead, D3D12_RESOURCE_STATE_COPY_DEST);
		const D3D12_TEXTURE_COPY_LOCATION source{ from, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, target{ to, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		list->CopyTextureRegion(&target, 0u, 0u, 0u, &source, nullptr);
		go(from, D3D12_RESOURCE_STATE_COPY_SOURCE, kRead);
		go(to, D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		return true;
	}

	void Forget() noexcept { knows = false; } // a picture went by without it

	// The picture to give on, of its own and from its corner on, to be read by a compute shader
	ID3D12Resource* Run(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Frame& f)
	{
		Constants c{};
		c.size[0] = f.width;
		c.size[1] = f.height;
		c.flags = (f.anew || !knows ? 1u : 0u) | (f.hardwareDepth ? 2u : 0u) | (f.inverted ? 4u : 0u) | (f.normals.of ? 8u : 0u) |
			(f.packedRoughness ? 16u : 0u) | (f.roughness.of ? 32u : 0u);
		c.exposure = f.exposure > 0.0f ? 1.0f / f.exposure : 1.0f;
		c.toPixels[0] = f.toPixels[0];
		c.toPixels[1] = f.toPixels[1];
		const Part* const in[kInputs] = { &f.color, &f.depth, &f.motion, &f.normals, &f.roughness, &f.diffuse, &f.specular };
		for (uint32_t i = 0; i < kInputs; ++i)
			c.base[i] = (in[i]->x & 0xFFFFu) | in[i]->y << 16;
		const Texture before = pictures & 1u ? HeldB : HeldA, now = pictures & 1u ? HeldA : HeldB;

		const uint64_t at = (pictures % kSlots) * uint64_t{ kReads + kWrites } * step;
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(at);
		for (uint32_t i = 0; i < kReads; ++i, cpu.ptr += step)
		{
			ID3D12Resource* const of = i < kInputs ? in[i]->of : texture[i == kInputs ? Cells : i == kInputs + 1u ? before : now].Get();
			D3D12_SHADER_RESOURCE_VIEW_DESC s{ of ? ReadAs(of->GetDesc().Format) : DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			s.Texture2D.MipLevels = 1u;
			device->CreateShaderResourceView(of, &s, cpu); // of none: all 0
		}
		for (const Texture i : { Cells, now, Out })
		{
			device->CreateUnorderedAccessView(texture[i].Get(), nullptr, nullptr, cpu);
			cpu.ptr += step;
		}
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
		gpu.ptr += at;
		ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1u, heaps);
		list->SetComputeRootSignature(shaders.root.Get());
		list->SetComputeRoot32BitConstants(0u, sizeof(c) / 4u, &c, 0u);
		list->SetComputeRootDescriptorTable(1u, gpu);
		const Texture writes[kSteps] = { Cells, now, Out };
		for (uint32_t i = 0; i < kSteps; ++i)
		{
			const uint32_t each = i == 2u ? 8u : 64u; // pixels to a group: a thread is a pixel, or a cell
			Go(list, writes[i], kRead, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			list->SetPipelineState(shaders.pipeline[i].Get());
			list->Dispatch((f.width + each - 1u) / each, (f.height + each - 1u) / each, 1u);
			Go(list, writes[i], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRead);
		}
		++pictures;
		knows = true;
		return texture[Out].Get();
	}

private:
	bool Textures(ID3D12Device* device, uint32_t width, uint32_t height, std::string& why)
	{
		const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
		for (uint32_t i = 0; i < kTextures; ++i)
		{
			D3D12_RESOURCE_DESC d{};
			d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
			d.Width = i == Out ? width : (width + 7u) / 8u;
			d.Height = i == Out ? height : (height + 7u) / 8u;
			d.DepthOrArraySize = d.MipLevels = 1u;
			d.Format = i == Out ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_R32G32B32A32_UINT;
			d.SampleDesc.Count = 1u;
			d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, kRead, nullptr, IID_PPV_ARGS(&texture[i]))))
				return why = "out of video memory", false;
			texture[i]->SetName(L"dlssg-to-xefg even light");
		}
		return true;
	}

	enum Texture : uint32_t { Cells, HeldA, HeldB, Out, kTextures };
	static constexpr uint32_t kInputs = 7u, kReads = kInputs + 3u, kWrites = 3u;
	static constexpr uint32_t kSlots = 16u; // pictures until the graphics card can't be at one any more
	static constexpr D3D12_RESOURCE_STATES kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	struct Constants
	{
		uint32_t size[2], flags;
		float exposure, toPixels[2];
		uint32_t unused[2], base[8];
	};
	static_assert(sizeof(Constants) == 64u);

	void Go(ID3D12GraphicsCommandList* list, Texture which, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) const
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { texture[which].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
		list->ResourceBarrier(1u, &b);
	}

	Shaders shaders;
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> texture[kTextures];
	uint32_t step = 0u;
	uint64_t pictures = 0u;
	bool knows = false;
};

inline bool EvenLight::Shaders::Make(ID3D12Device* device, std::string& why)
{
	struct { const char* source; size_t length; const char* entry; } const kPasses[kSteps] = {
		{ kRrEvenHlsl, sizeof(kRrEvenHlsl) - 1, "CellsCS" },
		{ kRrEvenHlsl, sizeof(kRrEvenHlsl) - 1, "HoldCS" },
		{ kRrEvenHlsl, sizeof(kRrEvenHlsl) - 1, "EvenCS" },
	};
	const D3D12_DESCRIPTOR_RANGE ranges[2] = {
		{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kReads, 0u, 0u, 0u },
		{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, kWrites, 0u, 0u, kReads },
	};
	D3D12_ROOT_PARAMETER p[2]{};
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { 0u, 0u, sizeof(Constants) / 4u };
	p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	p[1].DescriptorTable = { 2u, ranges };
	const D3D12_ROOT_SIGNATURE_DESC rd{ 2u, p };
	Microsoft::WRL::ComPtr<ID3DBlob> blob, error;
	if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
		FAILED(device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))))
		return why = "a root signature can't be made", false;
	for (uint32_t i = 0; i < kSteps; ++i)
	{
		Microsoft::WRL::ComPtr<ID3DBlob> code;
		D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = root.Get();
		const auto hit = hud_shaders::FindPrecompiledHudShader(kPasses[i].source, kPasses[i].length, kPasses[i].entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3);
		pd.CS = { hit.bytes, hit.size };
		if (!hit.bytes)
		{
			const auto compile = LoadSystemD3DCompile();
			error.Reset();
			if (!compile || FAILED(compile(kPasses[i].source, kPasses[i].length, "EvenLight.hlsl", nullptr, nullptr, kPasses[i].entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
				return why = std::string("a shader doesn't compile: ") + (error ? static_cast<const char*>(error->GetBufferPointer()) : "no d3dcompiler_47.dll"), false;
			pd.CS = { code->GetBufferPointer(), code->GetBufferSize() };
		}
		if (FAILED(device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipeline[i]))))
			return why = "a shader can't be used", false;
	}
	return true;
}

} // namespace rr
