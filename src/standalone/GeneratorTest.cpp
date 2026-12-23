// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frames for the standalone's tests: a blend of the two pictures, which runs on any D3D12 device and has nothing of Intel's. Only used with
// XEMFG_STANDALONE_TEST=1. It also shows whether a problem in a game is in XeFG or in the way to the display.

#include "Generator.h"

#include <wrl/client.h>

#include "XemfgBlend.h"

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
D3D12_RESOURCE_BARRIER Barrier(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) noexcept
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
	return b;
}
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

class TestGenerator final : public Generator
{
public:
	explicit TestGenerator(ID3D12Device* d) : device(d) {}
	const char* Name() const noexcept override { return "the test's blend"; }

	bool Create(ID3D12GraphicsCommandList*, uint32_t, uint32_t, std::string& error) override
	{
		before.Reset();
		if (pso)
			return true;
		D3D12_DESCRIPTOR_RANGE ranges[2]{};
		ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0 };
		ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 2 };
		D3D12_ROOT_PARAMETER p[2]{};
		p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		p[0].Constants = { 0, 0, 4 };
		p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		p[1].DescriptorTable = { 2, ranges };
		D3D12_ROOT_SIGNATURE_DESC desc{ 2, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, message;
		D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 96, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
		D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
		c.CS = { g_XemfgBlend, sizeof(g_XemfgBlend) };
		if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &message)) ||
			FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))) ||
			FAILED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap))) ||
			(c.pRootSignature = root.Get(), FAILED(device->CreateComputePipelineState(&c, IID_PPV_ARGS(&pso)))))
		{
			error = "its pipeline";
			return false;
		}
		size = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		return true;
	}
	void Destroy() noexcept override { before.Reset(); }

	bool Make(ID3D12GraphicsCommandList* list, const GeneratorInputs& in, ID3D12Resource* frame, uint32_t index, uint32_t count) override
	{
		if (!before)
		{
			D3D12_RESOURCE_DESC d = in.picture->GetDesc();
			D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, kRead, nullptr, IID_PPV_ARGS(&before))))
				return false;
			Keep(list, in.picture);
		}
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(turn) * 3u * size;
		gpu.ptr += static_cast<UINT64>(turn) * 3u * size;
		turn = (turn + 1u) % 32u;
		device->CreateShaderResourceView(before.Get(), nullptr, cpu);
		cpu.ptr += size;
		device->CreateShaderResourceView(in.picture, nullptr, cpu);
		cpu.ptr += size;
		device->CreateUnorderedAccessView(frame, nullptr, nullptr, cpu);
		struct { uint32_t w, h; float share; uint32_t unused; } k{ in.width, in.height, static_cast<float>(index) / static_cast<float>(count + 1u), 0u };
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		list->SetComputeRootSignature(root.Get());
		list->SetPipelineState(pso.Get());
		list->SetComputeRoot32BitConstants(0, 4, &k, 0);
		list->SetComputeRootDescriptorTable(1, gpu);
		list->Dispatch((in.width + 7u) / 8u, (in.height + 7u) / 8u, 1);
		if (index == count)
			Keep(list, in.picture);
		return true;
	}

private:
	void Keep(ID3D12GraphicsCommandList* list, ID3D12Resource* picture) noexcept
	{
		D3D12_RESOURCE_BARRIER b[2] = { Barrier(before.Get(), kRead, D3D12_RESOURCE_STATE_COPY_DEST), Barrier(picture, kRead, D3D12_RESOURCE_STATE_COPY_SOURCE) };
		list->ResourceBarrier(2, b);
		list->CopyResource(before.Get(), picture);
		b[0] = Barrier(before.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kRead);
		b[1] = Barrier(picture, D3D12_RESOURCE_STATE_COPY_SOURCE, kRead);
		list->ResourceBarrier(2, b);
	}

	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> pso;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12Resource> before;
	uint32_t size = 0u, turn = 0u;
};
} // namespace

std::unique_ptr<Generator> MakeTestGenerator(ID3D12Device* device) { return std::make_unique<TestGenerator>(device); }

} // namespace xemfg_standalone
