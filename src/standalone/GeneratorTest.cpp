// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frames for the standalone's tests: a blend of the two pictures, which runs on any D3D12 device and has nothing of Intel's. Only used with
// XEMFG_STANDALONE_TEST=1. It also shows whether a problem in a game is in XeFG or in the way to the display.

#include "Generator.h"

#include <Windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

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
	void Destroy() noexcept override
	{
		before.Reset();
		copied.Reset();
	}

	const char* OnlyEvenSteps() noexcept override { return nullptr; }

	bool Make(ID3D12GraphicsCommandList* list, const GeneratorInputs& in, ID3D12Resource* frame, uint32_t index, uint32_t count, float share) override
	{
		if (!before)
		{
			D3D12_RESOURCE_DESC d = in.picture->GetDesc();
			D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, kRead, nullptr, IID_PPV_ARGS(&before))))
				return false;
			Keep(list, in.picture);
		}
		if (index == 1u)
			Probe(list, in);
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
		struct { uint32_t w, h; float share; uint32_t unused; } k{ in.width, in.height, share > 0.0f ? share : static_cast<float>(index) / static_cast<float>(count + 1u), 0u };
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
	// XEMFG_STANDALONE_MOTION: the motion and the depth that a generator gets, at 16 x 9 places of every eighth picture, for a test that knows
	// what they have to be. Where the game gives a picture without its interface, the colours of both pictures there, too
	void Probe(ID3D12GraphicsCommandList* list, const GeneratorInputs& in) noexcept
	{
		wchar_t path[MAX_PATH]{};
		if (in.hudless && in.picture->GetDesc().Format == DXGI_FORMAT_R8G8B8A8_UNORM)
		{
			Small& old = smalls[(probes + 56u) % 64u];
			const uint8_t* m = nullptr;
			if (old.of && SUCCEEDED(old.of->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&m)))))
			{
				int says[2]{};
				const auto bits = [](double v) { const int n = static_cast<int>((v / 0.75 - 16.0) / 32.0 + 0.5); return n < 0 ? 0 : n > 7 ? 7 : n; };
				for (int t = 0; t < 2; ++t)
					says[t] = bits(m[t * 512] - 63.75) | bits(m[t * 512 + 1]) << 3 | bits(m[t * 512 + 2]) << 6;
				old.of->Unmap(0, nullptr);
				if (std::FILE* r = nullptr; _wfopen_s(&r, L"race_host.txt", L"a") == 0 && r)
				{
					std::fprintf(r, "host %llu: %d %d%s\n", static_cast<unsigned long long>(old.number), says[0], says[1], says[0] != says[1] ? "  <--" : "");
					std::fclose(r);
				}
				old.of.Reset();
			}
			Small& now = smalls[probes % 64u];
			D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_READBACK };
			D3D12_RESOURCE_DESC b{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 1024u, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
			if (SUCCEEDED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(now.of.ReleaseAndGetAddressOf()))))
			{
				now.number = in.number;
				ID3D12Resource* const both[2] = { in.picture, in.hudless };
				for (uint32_t t = 0u; t < 2u; ++t)
				{
					const D3D12_RESOURCE_STATES is = t == 0u ? kRead : D3D12_RESOURCE_STATE_COPY_DEST;
					auto x = Barrier(both[t], is, D3D12_RESOURCE_STATE_COPY_SOURCE);
					list->ResourceBarrier(1, &x);
					D3D12_TEXTURE_COPY_LOCATION to{}, source{};
					to.pResource = now.of.Get();
					to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
					to.PlacedFootprint = { t * 512u, { DXGI_FORMAT_R8G8B8A8_UNORM, 1u, 1u, 1u, 256u } };
					source.pResource = both[t];
					const D3D12_BOX box{ 5u, 5u, 0u, 6u, 6u, 1u };
					list->CopyTextureRegion(&to, 0, 0, 0, &source, &box);
					x = Barrier(both[t], D3D12_RESOURCE_STATE_COPY_SOURCE, is);
					list->ResourceBarrier(1, &x);
				}
			}
		}
		const uint32_t turnNow = probes++ % 8u;
		if (GetEnvironmentVariableW(L"XEMFG_STANDALONE_MOTION", path, MAX_PATH) == 0u)
			return;
		void* mapped = nullptr;
		if (turnNow == 4u && copied && SUCCEEDED(copied->Map(0, nullptr, &mapped))) // the graphics card is through with it: two pictures are on their way at most
		{
			const auto* const data = static_cast<const uint8_t*>(mapped);
			if (probed == 4u)
			{
				int says[2]{};
				for (uint32_t t = 0u; t < 2u; ++t)
				{
					const uint8_t* const c = data + places[2u + t].Offset + size_t{ 5u } * places[2u + t].Footprint.RowPitch + 5u * 4u;
					const auto bits = [](double v) { const int n = static_cast<int>((v / 0.75 - 16.0) / 32.0 + 0.5); return n < 0 ? 0 : n > 7 ? 7 : n; };
					says[t] = bits(c[0] - 63.75) | bits(c[1]) << 3 | bits(c[2]) << 6;
				}
				if (says[0] != says[1])
					if (std::FILE* r = nullptr; _wfopen_s(&r, L"race.txt", L"a") == 0 && r)
					{
						std::fprintf(r, "the host has %d and %d\n", says[0], says[1]);
						std::fclose(r);
					}
			}
			std::FILE* f = nullptr;
			if (_wfopen_s(&f, path, L"w") == 0 && f)
				for (uint32_t i = 0; i < 16u * 9u; ++i)
				{
					const uint32_t x = (2u * (i % 16u) + 1u) * in.motionWidth / 32u, y = (2u * (i / 16u) + 1u) * in.motionHeight / 18u;
					uint16_t m[2]{};
					float depth = 0.0f;
					std::memcpy(m, data + places[0].Offset + static_cast<size_t>(y) * places[0].Footprint.RowPitch + x * 4u, 4u);
					std::memcpy(&depth, data + places[1].Offset + static_cast<size_t>(y) * places[1].Footprint.RowPitch + x * 4u, 4u);
					std::fprintf(f, "%u,%u,%.3f,%.3f,%.4f", x * 2u, y * 2u, Half(m[0]), Half(m[1]), depth);
					for (uint32_t t = 2u; t < probed; ++t)
					{
						const uint8_t* const c = data + places[t].Offset + static_cast<size_t>(y * 2u) * places[t].Footprint.RowPitch + x * 8u;
						std::fprintf(f, ",%u,%u,%u", c[0], c[1], c[2]);
					}
					std::fprintf(f, "\n");
				}
			if (f)
				std::fclose(f);
			copied->Unmap(0, nullptr);
			copied.Reset();
		}
		if (turnNow != 0u)
			return;
		ID3D12Resource* const from[4] = { in.motion, in.depth, in.picture, in.hudless };
		probed = in.hudless && in.picture->GetDesc().Format == DXGI_FORMAT_R8G8B8A8_UNORM ? 4u : 2u;
		UINT64 end = 0u;
		for (uint32_t i = 0u; i < probed; ++i)
		{
			const D3D12_RESOURCE_DESC d = from[i]->GetDesc();
			UINT64 bytes = 0u;
			end = (end + 511u) & ~511ull;
			device->GetCopyableFootprints(&d, 0, 1, end, &places[i], nullptr, nullptr, &bytes);
			end += bytes;
		}
		D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_READBACK };
		D3D12_RESOURCE_DESC b{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, end, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(copied.ReleaseAndGetAddressOf()))))
			return;
		for (uint32_t i = 0u; i < probed; ++i)
		{
			const D3D12_RESOURCE_STATES is = i == 2u ? kRead : D3D12_RESOURCE_STATE_COPY_DEST;
			auto t = Barrier(from[i], is, D3D12_RESOURCE_STATE_COPY_SOURCE);
			list->ResourceBarrier(1, &t);
			D3D12_TEXTURE_COPY_LOCATION to{}, source{};
			to.pResource = copied.Get();
			to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
			to.PlacedFootprint = places[i];
			source.pResource = from[i];
			list->CopyTextureRegion(&to, 0, 0, 0, &source, nullptr);
			t = Barrier(from[i], D3D12_RESOURCE_STATE_COPY_SOURCE, is);
			list->ResourceBarrier(1, &t);
		}
	}
	static float Half(uint16_t h) noexcept
	{
		const int e = (h >> 10) & 31, m = h & 1023;
		const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m + 1024), e - 25);
		return (h & 0x8000) ? -v : v;
	}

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
	ComPtr<ID3D12Resource> before, copied;
	struct Small
	{
		ComPtr<ID3D12Resource> of;
		uint64_t number = 0u;
	} smalls[64];
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT places[4]{};
	uint32_t size = 0u, turn = 0u, probes = 0u, probed = 2u;
};
} // namespace

std::unique_ptr<Generator> MakeTestGenerator(ID3D12Device* device) { return std::make_unique<TestGenerator>(device); }

} // namespace xemfg_standalone
