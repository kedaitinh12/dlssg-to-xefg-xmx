// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/xmx/XmxPasses.cpp by itself, on WARP with D3D12's debug layer. XeFG's XMX network needs an Intel card, so a stand-in records what XeFG records: the
// passes of its flow nets, the splat, the stem and the blend, with the same constants, tables, views and barriers. The scene is one surface that moves by
// the same way everywhere, so that every generated picture is known: the first real one, moved by the frame's part of the way.
#include "../../src/xmx/XmxPasses.h"
#include "../../src/xmx/XeFGSplatPaddedCm.h"
#include "../../src/Log.h"

#include <Windows.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;

#ifdef AGILITY // the Direct3D 12 in the folder D3D12 beside this program, whose command lists have a vtable each: every frame goes into another list
extern "C"
{
__declspec(dllexport) extern const UINT D3D12SDKVersion = AGILITY;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
constexpr size_t Lists = 24;
#else
constexpr size_t Lists = 1;
#endif

namespace Log
{
void Write(std::string_view level, std::string_view message) { std::printf("  [%.*s] %.*s\n", int(level.size()), level.data(), int(message.size()), message.data()); }
bool IsEnabled() noexcept { return true; }
} // namespace Log

namespace
{
int failed = 0;
void Check(const char* what, bool ok, const std::string& how = {})
{
	std::printf("%-88s %s%s%s\n", what, ok ? "passed" : "FAILED", how.empty() ? "" : ": ", how.c_str());
	failed += !ok;
}
void Must(HRESULT hr, const char* what)
{
	if (SUCCEEDED(hr))
		return;
	std::printf("FAILED: %s: %08lx\n", what, static_cast<unsigned long>(hr));
	std::exit(1);
}
uint32_t U(float f) { return std::bit_cast<uint32_t>(f); }

// The output, a cell of the splat for every 2x2 of its pixels, and the flow at a quarter of it, in rows longer than the picture
constexpr uint32_t W = 160, H = 96, Cw = W / 2, Ch = H / 2, Fw = W / 4, Fh = H / 4, FlowRow = Fw + 8;
// The network's tensors: half of the output and a border of one pixel on each side, padded a little further. The one before the last layer is half of that
constexpr uint32_t Row = Cw + 4, Rows = Ch + 4, LowRow = Row / 2 + 1, LowRows = Rows / 2 + 1;
constexpr float WayX = 6.0f, WayY = -4.0f; // of the scene from the first real frame to the second, in output pixels
constexpr uint32_t Nets = XmxPasses::FlowPasses;

float Scene(float x, float y, int channel)
{
	return 0.5f + 0.2f * std::sin(x * 0.27f + channel) + 0.2f * std::sin(y * 0.23f - channel * 0.7f);
}

struct Bench
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12InfoQueue> messages;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> allocator;
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence;
	uint64_t value = 0;
	UINT step = 0;

	void Open()
	{
		ComPtr<ID3D12Debug> debug;
		if (Lists == 1 && SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) // its lists share a vtable
			debug->EnableDebugLayer();
		ComPtr<IDXGIFactory4> factory;
		ComPtr<IDXGIAdapter> warp;
		Must(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "a factory");
		Must(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)), "WARP");
		Must(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "a device");
		device.As(&messages);
		std::printf("debug layer: %s\n", messages ? "on" : "not there");
		const D3D12_COMMAND_QUEUE_DESC q{};
		Must(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "a queue");
		Must(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "an allocator");
		Must(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "a list");
		Must(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "a fence");
		step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	}
	void Run()
	{
		vtables.insert(*reinterpret_cast<void***>(list.Get())); // a closed one has another, which all of them share
		Must(list->Close(), "closing a list");
		ID3D12CommandList* one = list.Get();
		queue->ExecuteCommandLists(1, &one);
		Must(queue->Signal(fence.Get(), ++value), "a signal");
		while (fence->GetCompletedValue() < value)
			Sleep(0);
		Must(device->GetDeviceRemovedReason(), "the device");
		Must(allocator->Reset(), "an allocator");
		if (Lists > 1)
		{
			resting.emplace_back(std::move(allocator), std::move(list));
			if (resting.size() < Lists)
			{
				Must(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "an allocator");
				Must(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "a list");
				return;
			}
			std::tie(allocator, list) = std::move(resting.front());
			resting.erase(resting.begin());
		}
		Must(list->Reset(allocator.Get(), nullptr), "a list");
	}
	std::vector<std::pair<ComPtr<ID3D12CommandAllocator>, ComPtr<ID3D12GraphicsCommandList>>> resting;
	std::set<void**> vtables;
	uint32_t Errors() const
	{
		uint32_t errors = 0;
		for (UINT64 i = 0, n = messages ? messages->GetNumStoredMessages() : 0; i < n; i++)
		{
			SIZE_T size = 0;
			messages->GetMessage(i, nullptr, &size);
			std::vector<char> bytes(size);
			auto* const m = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
			if (FAILED(messages->GetMessage(i, m, &size)) || m->Severity > D3D12_MESSAGE_SEVERITY_ERROR)
				continue;
			if (errors++ < 6)
				std::printf("  debug layer %d: %s\n", int(m->ID), m->pDescription);
		}
		return errors;
	}

	ComPtr<ID3D12Resource> Buffer(uint64_t size, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT)
	{
		const D3D12_HEAP_PROPERTIES heap{ type };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
			type == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE };
		const auto state = type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST
			: D3D12_RESOURCE_STATE_COMMON;
		ComPtr<ID3D12Resource> buffer;
		Must(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&buffer)), "a buffer");
		return buffer;
	}
	// In a state that shaders read it in
	ComPtr<ID3D12Resource> Filled(const std::vector<uint32_t>& words)
	{
		const uint64_t size = words.size() * 4;
		auto to = Buffer(size), from = Buffer(size, D3D12_HEAP_TYPE_UPLOAD);
		void* at = nullptr;
		Must(from->Map(0, nullptr, &at), "a map");
		memcpy(at, words.data(), size);
		from->Unmap(0, nullptr);
		list->CopyBufferRegion(to.Get(), 0, from.Get(), 0, size);
		Barrier(to.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		Run();
		return to;
	}
	ComPtr<ID3D12Resource> Texture(DXGI_FORMAT format, uint32_t width, uint32_t height, D3D12_RESOURCE_STATES state)
	{
		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN,
			D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
		ComPtr<ID3D12Resource> texture;
		Must(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&texture)), "a texture");
		return texture;
	}
	ComPtr<ID3D12Resource> Picture(DXGI_FORMAT format, uint32_t width, uint32_t height, uint32_t channels, const std::function<float(uint32_t, uint32_t, uint32_t)>& of)
	{
		auto texture = Texture(format, width, height, D3D12_RESOURCE_STATE_COPY_DEST);
		const uint32_t pitch = (width * channels * 4 + 255) & ~255u;
		auto from = Buffer(uint64_t(pitch) * height, D3D12_HEAP_TYPE_UPLOAD);
		uint8_t* at = nullptr;
		Must(from->Map(0, nullptr, reinterpret_cast<void**>(&at)), "a map");
		for (uint32_t y = 0; y < height; y++)
			for (uint32_t x = 0; x < width; x++)
				for (uint32_t c = 0; c < channels; c++)
					reinterpret_cast<float*>(at + size_t(pitch) * y)[x * channels + c] = of(x, y, c);
		from->Unmap(0, nullptr);
		D3D12_TEXTURE_COPY_LOCATION to{ texture.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, source{ from.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		source.PlacedFootprint.Footprint = { format, width, height, 1, pitch };
		list->CopyTextureRegion(&to, 0, 0, 0, &source, nullptr);
		Barrier(texture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		Run();
		return texture;
	}
	void Barrier(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
	{
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		b.Transition = { resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
		list->ResourceBarrier(1, &b);
	}

	ComPtr<ID3DBlob> Signature(const std::vector<D3D12_ROOT_PARAMETER1>& parameters, ComPtr<ID3D12RootSignature>& made)
	{
		D3D12_STATIC_SAMPLER_DESC sampler{ D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP };
		sampler.MaxLOD = 1000.0f;
		D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{ D3D_ROOT_SIGNATURE_VERSION_1_1 };
		desc.Desc_1_1 = { UINT(parameters.size()), parameters.data(), 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, error;
		if (const HRESULT hr = D3D12SerializeVersionedRootSignature(&desc, &blob, &error); FAILED(hr))
			Must(hr, error ? static_cast<const char*>(error->GetBufferPointer()) : "a root signature");
		Must(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&made)), "a root signature");
		return blob;
	}
	ComPtr<ID3D12PipelineState> Pipeline(ID3D12RootSignature* signature, const void* code, size_t size)
	{
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
		desc.pRootSignature = signature;
		desc.CS = { code, size };
		ComPtr<ID3D12PipelineState> pso;
		Must(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)), "a pipeline");
		return pso;
	}
	ComPtr<ID3D12PipelineState> Compiled(ID3D12RootSignature* signature, const char* hlsl)
	{
		ComPtr<ID3DBlob> code, error;
		if (const HRESULT hr = D3DCompile(hlsl, strlen(hlsl), nullptr, nullptr, nullptr, "main", "cs_5_1", 0, 0, &code, &error); FAILED(hr))
			Must(hr, error ? static_cast<const char*>(error->GetBufferPointer()) : "a shader");
		return Pipeline(signature, code->GetBufferPointer(), code->GetBufferSize());
	}
};

// A pass of a flow net: says that it ran. The last one writes the flows for the time that it's given
const char* const NetCode = R"(
cbuffer C : register(b0) { uint slot, last, width, height, row; float toPrevious0, toPrevious1, toNext0, toNext1; };
RWByteAddressBuffer ran : register(u0);
RWByteAddressBuffer flows : register(u1);
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
	if (all(id == 0))
		ran.InterlockedAdd(slot << 2, 1);
	if (last && id.x < width && id.y < height)
		flows.Store2((row * id.y + id.x) << 3, uint2(f32tof16(toPrevious0) | f32tof16(toPrevious1) << 16, f32tof16(toNext0) | f32tof16(toNext1) << 16));
})";

// XeFG's stem as far as the blend needs it: the two frames along the flow and along the vectors, in textures, next along the vectors in the alphas
const char* const StemCode = R"(
cbuffer C : register(b6) { uint4 bases[2]; uint2 size; float2 texel; uint4 a, b; float2 vectorScale, cellOffset; float2 pad1, toOutput; uint4 clear; uint4 c, d; float2 pad2, texel0;
	float2 texel1; uint flowWidth; float flowScale; uint pq, sameSize; float time; };
cbuffer Weights : register(b2) { uint4 w; }; cbuffer Scales : register(b3) { float4 s; }; cbuffer Biases : register(b4) { float4 o; };
SamplerState linearClamp : register(s0);
ByteAddressBuffer flows : register(t0); Texture2D<float4> previous : register(t2); Texture2D<float4> next : register(t3); Texture2D<float2> vectors : register(t4);
Texture2D<float> depths : register(t5); Texture2D<float> dither : register(t6); ByteAddressBuffer splat : register(t8);
RWByteAddressBuffer features : register(u0); RWTexture2D<float4> warps[4] : register(u1);
[numthreads(8, 16, 1)] void main(uint3 id : SV_DispatchThreadID)
{
	if (all(id.xy < clear.zw))
		features.Store4((clear.z * id.y + id.x) << 4, w.xxxx + asuint(s.xxxx) + asuint(o.xxxx));
	for (uint i = 0; i < 4; i++)
	{
		const uint2 p = 2 * id.xy + uint2(i & 1, i >> 1);
		if (any(p >= size)) continue;
		const float2 at = p + 0.5, motion = vectors.Load(int3(p / 2, 0)) * vectorScale * toOutput;
		const uint2 f = flows.Load2(0);
		const float4 flow = float4(f16tof32(f.x), f16tof32(f.x >> 16), f16tof32(f.y), f16tof32(f.y >> 16)) * flowScale;
		const float3 n = next.SampleLevel(linearClamp, (at - motion + bases[1].xy) * texel1, 0).rgb;
		warps[0][p] = float4(previous.SampleLevel(linearClamp, (at + flow.xy + bases[0].xy) * texel0, 0).rgb, n.r);
		warps[1][p] = float4(next.SampleLevel(linearClamp, (at + flow.zw + bases[1].xy) * texel1, 0).rgb, n.g);
		warps[2][p] = float4(previous.SampleLevel(linearClamp, (at + motion * time / (1.0 - time) + bases[0].xy) * texel0, 0).rgb, n.b);
		warps[3][p] = depths.Load(int3(p / 2, 0)) + dither.Load(int3(0, 0, 0)) + splat.Load(0) * 0.0;
	}
})";

// XeFG's own blend here: a color that no picture has
const char* const BlendCode = R"(
RWTexture2D<float4> output : register(u0);
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID) { output[id.xy] = float4(9, 0, 9, 1); })";

enum Table : uint32_t
{
	// The stem's first table and its sixth, as XeFG lays them out (the root signatures in libxess_fg.dll 1.3.1 and 1.3.4)
	TFlowsSrv, TSplatSrv, TFeaturesUav, TWarpUavs, TCbv1 = TWarpUavs + 4, TCbv2, TCbv3, TCbv4, TDither,
	TPrevious, TNext, TVectors, TDepth, TSplatUav, TWeights, TScales, TBiases, THeadWeights, THeadScales, THeadBiases, TLow, TFeaturesSrv, TWarpSrvs, // 4
	TOutput = TWarpSrvs + 4, TBlendCbv, Tables
};

// What the test gives, and what may be wrong with it
struct Setup
{
	const char* name;
	bool byVectors = true;  // the blend's weights: the picture is the frames along the vectors, or along the flow
	bool narrow = false;    // the weights of Alchemist and Meteor Lake
	bool part = false;      // the real frames are parts of larger textures, and the output has a base
	bool wrongLayer = false; // a tensor of another size
	bool wrongNets = false;  // a pass too few
};

// What XeFG does in Execute, for one generated frame
class FakeXeFg
{
public:
	FakeXeFg(Bench& on, const Setup& what) : b(on), setup(what)
	{
		baseX = setup.part ? 16 : 0, baseY = setup.part ? 8 : 0;
		const uint32_t w = W + 2 * baseX, h = H + 2 * baseY;
		width = w, height = h;
		for (int i = 0; i < 2; i++)
			frames[i] = b.Picture(DXGI_FORMAT_R32G32B32A32_FLOAT, w, h, 4, [&](uint32_t x, uint32_t y, uint32_t c)
				{ return Scene(float(x) - baseX + 0.5f - i * WayX, float(y) - baseY + 0.5f - i * WayY, int(c)); });
		vectors = b.Picture(DXGI_FORMAT_R32G32_FLOAT, Cw, Ch, 2, [](uint32_t, uint32_t, uint32_t c) { return c ? -WayY : -WayX; });
		depth = b.Picture(DXGI_FORMAT_R32_FLOAT, Cw, Ch, 1, [](uint32_t, uint32_t, uint32_t) { return 0.5f; });
		dither = b.Picture(DXGI_FORMAT_R32_FLOAT, 32, 32, 1, [](uint32_t x, uint32_t y, uint32_t) { return float((x * 7 + y * 13) % 32) / 32.0f; });
		output = b.Texture(DXGI_FORMAT_R32G32B32A32_FLOAT, w, h, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		for (auto& warp : warps)
			warp = b.Texture(DXGI_FORMAT_R32G32B32A32_FLOAT, W, H, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		flows = b.Filled(std::vector<uint32_t>(FlowRow * Fh * 2));
		splat = b.Filled(std::vector<uint32_t>(Cw * Ch * 2));
		features = b.Filled(std::vector<uint32_t>(Row * Rows * 4));
		low = b.Filled(std::vector<uint32_t>(LowRow * LowRows * 4 + 4));
		ran = b.Buffer((Nets + 1) * 4);
		stemBuffer = b.Filled(std::vector<uint32_t>(3 * 1280 / 4));
		weights = b.Filled(std::vector<uint32_t>(9 * 512 / 4));
		sixteen = b.Filled(std::vector<uint32_t>(64));
		// The blend's five weights are sigmoids of these: previous among the vectors' warps, the vectors' among all warps, previous among the flow's,
		// previous among the unwarped, the warps among everything
		std::vector<uint32_t> biases;
		for (const float bias : { 0.0f, setup.byVectors ? 30.0f : -30.0f, 0.0f, 0.0f, 30.0f })
			biases.insert(biases.end(), 4, U(bias));
		headBiases = b.Filled(biases);
		headWeights = b.Filled(std::vector<uint32_t>(1024 / 4));

		const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Tables, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
		Must(b.device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)), "a heap");
		auto cpuDesc = heapDesc;
		cpuDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
		Must(b.device->CreateDescriptorHeap(&cpuDesc, IID_PPV_ARGS(&cpuHeap)), "a heap");
		const auto srv = [&](uint32_t at, ID3D12Resource* of) { b.device->CreateShaderResourceView(of, nullptr, Cpu(at)); };
		const auto uav = [&](uint32_t at, ID3D12Resource* of) { b.device->CreateUnorderedAccessView(of, nullptr, nullptr, Cpu(at)); };
		srv(TPrevious, frames[0].Get()), srv(TNext, frames[1].Get()), srv(TVectors, vectors.Get()), srv(TDepth, depth.Get()), srv(TDither, dither.Get());
		uav(TOutput, output.Get());
		for (uint32_t i = 0; i < 4; i++)
			srv(TWarpSrvs + i, warps[i].Get()), uav(TWarpUavs + i, warps[i].Get());
		RawUav(TFeaturesUav, features.Get(), Row * Rows * 16, Cpu(TFeaturesUav));
		RawUav(TSplatUav, splat.Get(), Cw * Ch * 8, Cpu(TSplatUav));
		RawUav(TSplatUav, splat.Get(), Cw * Ch * 8, { cpuHeap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(TSplatUav) * b.step });
		for (uint32_t i = 0; i < 3; i++)
		{
			const D3D12_CONSTANT_BUFFER_VIEW_DESC view{ stemBuffer->GetGPUVirtualAddress() + i * 1280, 1280 };
			b.device->CreateConstantBufferView(&view, Cpu(TCbv2 + i));
			if (i == 0)
				b.device->CreateConstantBufferView(&view, Cpu(TCbv1));
		}
		const D3D12_CONSTANT_BUFFER_VIEW_DESC view{ stemBuffer->GetGPUVirtualAddress(), 256 };
		b.device->CreateConstantBufferView(&view, Cpu(TBlendCbv));

		const auto constants = [](UINT reg, UINT count) { D3D12_ROOT_PARAMETER1 p{ D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS }; p.Constants = { reg, 0, count }; return p; };
		const auto view1 = [](D3D12_ROOT_PARAMETER_TYPE type, UINT reg) { D3D12_ROOT_PARAMETER1 p{ type }; p.Descriptor = { reg, 0, D3D12_ROOT_DESCRIPTOR_FLAG_NONE }; return p; };
		std::vector<D3D12_DESCRIPTOR_RANGE1> ranges;
		ranges.reserve(64);
		const auto tableOf = [&](std::initializer_list<D3D12_DESCRIPTOR_RANGE1> of)
			{
				const size_t first = ranges.size();
				ranges.insert(ranges.end(), of);
				D3D12_ROOT_PARAMETER1 p{ D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE };
				p.DescriptorTable = { UINT(of.size()), &ranges[first] };
				return p;
			};
		const auto range = [](D3D12_DESCRIPTOR_RANGE_TYPE type, UINT reg, UINT count = 1)
			{ return D3D12_DESCRIPTOR_RANGE1{ type, count, reg, 0, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND }; };
		const auto table = [&](D3D12_DESCRIPTOR_RANGE_TYPE type, UINT reg) { return tableOf({ range(type, reg) }); };
		constexpr auto Srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
		constexpr auto Uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
		constexpr auto Cbv = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
		b.Signature({ constants(0, 9), view1(D3D12_ROOT_PARAMETER_TYPE_UAV, 0), view1(D3D12_ROOT_PARAMETER_TYPE_UAV, 1) }, netSignature);
		for (auto& net : nets)
			net = b.Compiled(netSignature.Get(), NetCode);
		b.Signature({ table(Srv, 0), table(Srv, 1), table(Uav, 8), constants(5, 10) }, splatSignature);
		splatPipeline = b.Pipeline(splatSignature.Get(), XeFGSplatPadded17, sizeof(XeFGSplatPadded17));
		const auto stemBlob = b.Signature({ tableOf({ range(Srv, 0), range(Srv, 8), range(Uav, 0, 5) }), table(Srv, 2), table(Srv, 3), table(Srv, 4), table(Srv, 5),
			tableOf({ range(Cbv, 1, 4), range(Srv, 6) }), constants(6, 51) }, stemSignature);
		stemPipeline = b.Compiled(stemSignature.Get(), StemCode);
		std::vector<D3D12_ROOT_PARAMETER1> blend{ constants(0, 4), table(Cbv, 1) };
		for (UINT i = 2; i < 14; i++)
			blend.push_back(table(Srv, i));
		blend.push_back(table(Uav, 0));
		for (UINT i = 15; i < 20; i++)
			blend.push_back(table(Srv, i));
		b.Signature(blend, blendSignature);
		blendPipeline = b.Compiled(blendSignature.Get(), BlendCode);

		XmxPasses::Learn(splatPipeline.Get(), splatSignature.Get(), { XmxPasses::Pass::Splat, XeFGSplatPadded17 }, nullptr, 0);
		XmxPasses::Known stem{ XmxPasses::Pass::Stem };
		stem.low = true;
		XmxPasses::Learn(stemPipeline.Get(), stemSignature.Get(), stem, stemBlob->GetBufferPointer(), stemBlob->GetBufferSize());
	}

	// time: what XeFG is given. The game's frame has its views written with the first
	void Execute(float time, bool first)
	{
		auto* const list = b.list.Get();
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		if (first)
		{
			const uint64_t lowSize = LowRow * LowRows * 16 + (setup.wrongLayer ? 16 : 0);
			RawSrv(TFlowsSrv, flows.Get(), FlowRow * Fh * 8), RawSrv(TSplatSrv, splat.Get(), Cw * Ch * 8), RawSrv(TWeights, weights.Get(), 9 * 512);
			RawSrv(TScales, sixteen.Get(), 64), RawSrv(TBiases, sixteen.Get(), 64), RawSrv(THeadWeights, headWeights.Get(), setup.narrow ? 768 : 1024);
			RawSrv(THeadScales, sixteen.Get(), 80), RawSrv(THeadBiases, headBiases.Get(), 80), RawSrv(TLow, low.Get(), lowSize), RawSrv(TFeaturesSrv, features.Get(), Row * Rows * 16);
		}

		constexpr auto Read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
		constexpr auto Write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
		constexpr auto Common = D3D12_RESOURCE_STATE_COMMON; // which buffers go back to after every submission
		b.Barrier(flows.Get(), Common, Write);
		for (uint32_t i = first ? 0 : 1; i < Nets + 1 - (setup.wrongNets ? 1 : 0); i++)
		{
			const bool last = i == Nets - (setup.wrongNets ? 1 : 0);
			list->SetPipelineState(nets[i].Get());
			list->SetComputeRootSignature(netSignature.Get());
			// Way is where the scene goes, so a pixel comes from time times it before
			const uint32_t words[] = { i, last, Fw, Fh, FlowRow, U(-time * WayX), U(-time * WayY), U((1.0f - time) * WayX), U((1.0f - time) * WayY) };
			list->SetComputeRoot32BitConstants(0, UINT(std::size(words)), words, 0);
			list->SetComputeRootUnorderedAccessView(1, ran->GetGPUVirtualAddress());
			list->SetComputeRootUnorderedAccessView(2, flows->GetGPUVirtualAddress());
			list->Dispatch((Fw + 7) / 8, (Fh + 7) / 8, 1);
			D3D12_RESOURCE_BARRIER uav{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
			list->ResourceBarrier(1, &uav);
		}
		b.Barrier(flows.Get(), Write, Read);

		b.Barrier(splat.Get(), Common, Write);
		const UINT zero[4]{};
		list->ClearUnorderedAccessViewUint(Gpu(TSplatUav), { cpuHeap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(TSplatUav) * b.step }, splat.Get(), zero, 0, nullptr);
		D3D12_RESOURCE_BARRIER cleared{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		cleared.UAV.pResource = splat.Get();
		list->ResourceBarrier(1, &cleared);
		list->SetPipelineState(splatPipeline.Get());
		list->SetComputeRootSignature(splatSignature.Get());
		const float scaleX = (1.0f - time) * Cw / W, scaleY = (1.0f - time) * Ch / H;
		const uint32_t splatWords[10] = { Cw, Ch, Cw, Ch, U(scaleX), U(scaleY) };
		list->SetComputeRootDescriptorTable(0, Gpu(TVectors));
		list->SetComputeRootDescriptorTable(1, Gpu(TDepth));
		list->SetComputeRootDescriptorTable(2, Gpu(TSplatUav));
		list->SetComputeRoot32BitConstants(3, 10, splatWords, 0);
		list->Dispatch((Cw + 7) / 8, (Ch + 15) / 16, 1);
		b.Barrier(splat.Get(), Write, Read);

		uint32_t s[51]{};
		s[0] = s[4] = baseX, s[1] = s[5] = baseY, s[2] = s[6] = s[8] = W, s[3] = s[7] = s[9] = H;
		s[10] = U(1.0f / W), s[11] = U(1.0f / H), s[12] = s[16] = Cw, s[13] = s[17] = Ch, s[18] = U(2.0f), s[19] = U(2.0f), s[20] = U(scaleX), s[21] = U(scaleY);
		s[26] = U(float(W) / Cw), s[27] = U(float(H) / Ch), s[28] = Cw, s[29] = Ch, s[30] = Row, s[31] = Rows, s[36] = Fw, s[37] = Fh, s[38] = W, s[39] = H;
		s[42] = s[44] = U(1.0f / width), s[43] = s[45] = U(1.0f / height), s[46] = FlowRow, s[47] = U(1.0f), s[50] = U(time);
		b.Barrier(features.Get(), Common, Write);
		for (auto& warp : warps)
			b.Barrier(warp.Get(), Read, Write);
		list->SetPipelineState(stemPipeline.Get());
		list->SetComputeRootSignature(stemSignature.Get());
		const uint32_t stemTables[] = { TFlowsSrv, TPrevious, TNext, TVectors, TDepth, TCbv1 };
		for (uint32_t i = 0; i < std::size(stemTables); i++)
			list->SetComputeRootDescriptorTable(i, Gpu(stemTables[i]));
		list->SetComputeRoot32BitConstants(6, 51, s, 0);
		list->Dispatch((Row + 7) / 8, (Rows + 15) / 16, 1);
		b.Barrier(features.Get(), Write, Read);
		for (auto& warp : warps)
			b.Barrier(warp.Get(), Write, Read);

		list->SetPipelineState(blendPipeline.Get());
		list->SetComputeRootSignature(blendSignature.Get());
		const uint32_t none[4]{};
		list->SetComputeRoot32BitConstants(0, 4, none, 0);
		const uint32_t blendTables[] = { TBlendCbv, TWeights, TScales, TBiases, THeadWeights, THeadScales, THeadBiases, TLow, TFeaturesSrv, TWarpSrvs, TWarpSrvs + 1, TWarpSrvs + 2,
			TWarpSrvs + 3, TOutput, TPrevious, TPrevious, TPrevious, TPrevious, TNext };
		for (uint32_t i = 0; i < std::size(blendTables); i++)
			list->SetComputeRootDescriptorTable(1 + i, Gpu(blendTables[i]));
		list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
	}

	// The largest difference of the generated picture from the scene at t, away from its border. Own: XeFG's blend wrote it
	float Off(float t, bool& own)
	{
		const uint32_t pitch = (width * 16 + 255) & ~255u;
		auto back = b.Buffer(uint64_t(pitch) * height, D3D12_HEAP_TYPE_READBACK);
		b.Barrier(output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		D3D12_TEXTURE_COPY_LOCATION to{ back.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }, from{ output.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		to.PlacedFootprint.Footprint = { DXGI_FORMAT_R32G32B32A32_FLOAT, width, height, 1, pitch };
		b.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
		b.Barrier(output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		b.Run();
		uint8_t* at = nullptr;
		Must(back->Map(0, nullptr, reinterpret_cast<void**>(&at)), "a map");
		float most = 0.0f;
		own = false;
		constexpr uint32_t Border = 20;
		for (uint32_t y = Border; y < H - Border; y++)
			for (uint32_t x = Border; x < W - Border; x++)
				for (int c = 0; c < 3; c++)
				{
					const float got = reinterpret_cast<const float*>(at + size_t(pitch) * (y + baseY))[(x + baseX) * 4 + c];
					own = own || got == 9.0f;
					most = (std::max)(most, std::abs(got - Scene(x + 0.5f - t * WayX, y + 0.5f - t * WayY, c)));
				}
		back->Unmap(0, nullptr);
		return most;
	}
	// How often each pass of the flow nets ran since the last call
	std::vector<uint32_t> Ran()
	{
		auto back = b.Buffer((Nets + 1) * 4, D3D12_HEAP_TYPE_READBACK);
		b.list->CopyBufferRegion(back.Get(), 0, ran.Get(), 0, (Nets + 1) * 4);
		b.Run();
		uint32_t* at = nullptr;
		Must(back->Map(0, nullptr, reinterpret_cast<void**>(&at)), "a map");
		std::vector<uint32_t> now(at, at + Nets + 1), since(now);
		back->Unmap(0, nullptr);
		for (size_t i = 0; i < before.size(); i++)
			since[i] -= before[i];
		before = now;
		return since;
	}

	uint32_t baseX = 0, baseY = 0;

private:
	D3D12_CPU_DESCRIPTOR_HANDLE Cpu(uint32_t at) const { return { heap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(at) * b.step }; }
	D3D12_GPU_DESCRIPTOR_HANDLE Gpu(uint32_t at) const { return { heap->GetGPUDescriptorHandleForHeapStart().ptr + UINT64(at) * b.step }; }
	void RawSrv(uint32_t at, ID3D12Resource* of, uint64_t size)
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC view{ DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
		view.Buffer = { 0, UINT(size / 4), 0, D3D12_BUFFER_SRV_FLAG_RAW };
		b.device->CreateShaderResourceView(of, &view, Cpu(at));
	}
	void RawUav(uint32_t, ID3D12Resource* of, uint64_t size, D3D12_CPU_DESCRIPTOR_HANDLE to)
	{
		D3D12_UNORDERED_ACCESS_VIEW_DESC view{ DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER };
		view.Buffer = { 0, UINT(size / 4), 0, 0, D3D12_BUFFER_UAV_FLAG_RAW };
		b.device->CreateUnorderedAccessView(of, nullptr, &view, to);
	}

	Bench& b;
	const Setup setup;
	uint32_t width = 0, height = 0;
	ComPtr<ID3D12Resource> frames[2], vectors, depth, dither, output, warps[4], flows, splat, features, low, ran, stemBuffer, weights, sixteen, headWeights, headBiases;
	ComPtr<ID3D12DescriptorHeap> heap, cpuHeap;
	ComPtr<ID3D12RootSignature> netSignature, splatSignature, stemSignature, blendSignature;
	ComPtr<ID3D12PipelineState> nets[Nets + 1], splatPipeline, stemPipeline, blendPipeline;
	std::vector<uint32_t> before = std::vector<uint32_t>(Nets + 1);
};

struct Seen
{
	uint32_t ran[3]{};
	float off[3]{};
	bool own[3]{};
};

std::string Say(const Seen& seen)
{
	char text[160];
	std::snprintf(text, sizeof(text), "%.4f, %.4f, %.4f off, ran %02x %02x %02x, %d %d %d of XeFG's own", seen.off[0], seen.off[1], seen.off[2], seen.ran[0], seen.ran[1],
		seen.ran[2], seen.own[0], seen.own[1], seen.own[2]);
	return text;
}

// Three frames between the two real ones
Seen Pair(Bench& bench, FakeXeFg& xefg, XmxPasses::Context& context, uint64_t pair, const XmxPasses::Frame& of)
{
	Seen seen;
	for (uint32_t i = 1; i <= 3; i++)
	{
		XmxPasses::Frame frame = of;
		frame.pair = pair, frame.index = i, frame.count = 3, frame.padSplat = true;
		frame.width = W, frame.height = H, frame.baseX = xefg.baseX, frame.baseY = xefg.baseY;
		const float t = float(i) / 4.0f;
		{
			XmxPasses::Scope scope(&context, bench.list.Get(), frame);
			xefg.Execute(scope.Time(t), i == 1);
			seen.ran[i - 1] = scope.Finish(true);
		}
		seen.off[i - 1] = xefg.Off(t, seen.own[i - 1]);
	}
	return seen;
}

constexpr float Close = 0.02f; // between two pictures of the scene a quarter of the way apart there are 0.1

void Run(Bench& bench, const Setup& setup)
{
	std::printf("== %s\n", setup.name);
	const XmxPasses::Seen before = XmxPasses::Count();
	FakeXeFg xefg(bench, setup);
	XmxPasses::Context context(bench.device.Get(), before);
	const XmxPasses::Seen now = XmxPasses::Count();
	Check("the splat and the stem are known", now.padded == before.padded + 1 && now.scales == before.scales + 1 && now.stems == before.stems + 1);

	XmxPasses::Frame all;
	all.scaleFlows = all.shareFlows = all.sharp = true;
	constexpr uint32_t Whole = XmxPasses::RanSplat | XmxPasses::RanScaled | XmxPasses::RanSharp | XmxPasses::RanMap;

	uint64_t pair = 1;
	Seen seen = Pair(bench, xefg, context, pair++, all);
	Check("until its pipelines are made XeFG's blend runs", seen.own[0] && !(seen.ran[0] & XmxPasses::RanMap), Say(seen));
	const ULONGLONG began = GetTickCount64();
	if (setup.wrongLayer)
	{
		seen = Pair(bench, xefg, context, pair++, all);
		const auto status = XmxPasses::Last();
		Check("a tensor of another size leaves the blend to XeFG, and the menu says why", seen.own[0] && seen.own[1] && seen.own[2] && !status.sharpWhy.empty() &&
			!((seen.ran[0] | seen.ran[1] | seen.ran[2]) & (XmxPasses::RanSharp | XmxPasses::RanMap)) && (seen.ran[2] & XmxPasses::RanShared), Say(seen) + ", " + status.sharpWhy);
		return;
	}
	bool first = false; // the sharper blend with XeFG's own stem. Where the pipelines are made quickly it's only in the pair above
	const auto look = [&]
		{
			for (int i = 0; i < 3; i++)
				if ((seen.ran[i] & XmxPasses::RanSharp) && !(seen.ran[i] & XmxPasses::RanMap) && !std::exchange(first, true))
					Check("the sharper blend after XeFG's own stem", !seen.own[i] && seen.off[i] < Close, Say(seen));
		};
	look();
	do
	{
		seen = Pair(bench, xefg, context, pair++, all);
		look();
	} while ((seen.ran[0] & seen.ran[1] & seen.ran[2] & XmxPasses::RanMap) == 0 && GetTickCount64() - began < 180000);
	Check("it came after XeFG's own stem first", first);

	xefg.Ran();
	seen = Pair(bench, xefg, context, pair++, all);
	const auto times = xefg.Ran();
	const auto status = XmxPasses::Last();
	const auto good = [](const Seen& s) { return !s.own[0] && !s.own[1] && !s.own[2] && s.off[0] < Close && s.off[1] < Close && s.off[2] < Close; };
	if (setup.wrongNets)
	{
		Check("a pass too few: each frame has XeFG's own time from then on, and the menu says why", good(seen) && !status.why.empty() &&
			!((seen.ran[0] | seen.ran[1] | seen.ran[2]) & (XmxPasses::RanScaled | XmxPasses::RanShared)) && times[1] == 3, Say(seen) + ", " + status.why);
		return;
	}
	Check("everything: each picture is the scene at its time", good(seen) && status.why.empty() && status.sharpWhy.empty(), Say(seen) + " " + status.why + status.sharpWhy);
	// The middle frame's flows are the nets' as they are
	Check("what ran in them", seen.ran[0] == Whole && seen.ran[1] == ((Whole & ~XmxPasses::RanScaled) | XmxPasses::RanShared) && seen.ran[2] == (Whole | XmxPasses::RanShared));
	Check("the flow nets ran once, their last pass for each frame", times[0] == 1 && std::all_of(times.begin() + 1, times.end() - 1, [](uint32_t n) { return n == 1; }) &&
		times[Nets] == 3, std::to_string(times[1]) + " and " + std::to_string(times[Nets]));

	XmxPasses::Frame anew = all;
	anew.shareFlows = false;
	seen = Pair(bench, xefg, context, pair++, anew);
	Check("not shared: the same pictures, the nets run for each", good(seen) && xefg.Ran()[1] == 3 && !(seen.ran[2] & XmxPasses::RanShared), Say(seen));
	XmxPasses::Frame own = all;
	own.scaleFlows = false;
	seen = Pair(bench, xefg, context, pair++, own);
	Check("with XeFG's own times", good(seen) && xefg.Ran()[1] == 3 && !(seen.ran[0] & XmxPasses::RanScaled) && (seen.ran[2] & XmxPasses::RanMap), Say(seen));
	XmxPasses::Frame plain = all;
	plain.sharp = false;
	seen = Pair(bench, xefg, context, pair++, plain);
	Check("Sharper motion off: XeFG's stem and blend", seen.own[0] && seen.own[1] && seen.own[2] && !(seen.ran[2] & (XmxPasses::RanSharp | XmxPasses::RanMap)) &&
		(seen.ran[2] & XmxPasses::RanShared), Say(seen));
	seen = Pair(bench, xefg, context, pair++, all);
	Check("and on again", good(seen), Say(seen));

	// A frame that XeFG refused doesn't leave its flows to the next ones
	{
		XmxPasses::Frame frame = all;
		frame.pair = pair, frame.index = 1, frame.count = 3, frame.width = W, frame.height = H;
		XmxPasses::Scope scope(&context, bench.list.Get(), frame);
		xefg.Execute(scope.Time(0.25f), true);
		scope.Finish(false);
		bench.Run();
	}
	xefg.Ran();
	{
		XmxPasses::Frame frame = all;
		frame.pair = pair++, frame.index = 2, frame.count = 3, frame.width = W, frame.height = H, frame.sharp = false;
		XmxPasses::Scope scope(&context, bench.list.Get(), frame);
		xefg.Execute(scope.Time(0.5f), false);
		const uint32_t ran = scope.Finish(true);
		bench.Run();
		Check("after a frame that failed the nets run again", xefg.Ran()[1] == 1 && !(ran & XmxPasses::RanShared));
	}
}
} // namespace

int main()
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	Bench bench;
	bench.Open();
	D3D12_FEATURE_DATA_D3D12_OPTIONS4 options{};
	bench.device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options, sizeof(options));
	std::printf("16-bit floats: %d\n", options.Native16BitShaderOpsSupported);
	{
		// This program in XeFG's place, whose pipelines are watched, and then something else in it
		const uint32_t none = XmxPasses::Count().made;
		const bool watched = XmxPasses::Watch(bench.device.Get(), GetModuleHandleW(nullptr));
		const Setup usual{ "" };
		const FakeXeFg one(bench, usual);
		const uint32_t some = XmxPasses::Count().made;
		const bool again = XmxPasses::Watch(bench.device.Get(), GetModuleHandleW(L"kernel32.dll"));
		const FakeXeFg other(bench, usual);
		const uint32_t after = XmxPasses::Count().made;
		Check("XeFG's pipelines are seen, and nobody else's", watched && again && none == 0 && some > 20 && after == some, std::to_string(none) + " " + std::to_string(some) + " " + std::to_string(after));
	}
	Setup setup{ "along the vectors" };
	Run(bench, setup);
	setup = { "along the flow, the weights as on Alchemist" };
	setup.byVectors = false, setup.narrow = true;
	Run(bench, setup);
	setup = { "real frames in a part of their textures" };
	setup.part = true;
	Run(bench, setup);
	setup = { "along the flow, in a part of their textures" };
	setup.part = true, setup.byVectors = false;
	Run(bench, setup);
	setup = { "a tensor of another size" };
	setup.wrongLayer = true;
	Run(bench, setup);
	setup = { "a pass too few" };
	setup.wrongNets = true;
	Run(bench, setup);
	const uint32_t errors = bench.Errors();
	if (Lists == 1)
		Check("the debug layer has nothing to say", !errors && bench.messages, std::to_string(errors) + " errors");
	else
		Check("the lists have more vtables than eight", bench.vtables.size() > 8, std::to_string(bench.vtables.size()));
	std::printf("== %d failed\n", failed);
	return failed ? 1 : 0;
}
