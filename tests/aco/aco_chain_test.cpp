// SPDX-License-Identifier: GPL-3.0-or-later
//
// ACO's kernels in the U-Net's chain (MfgUNetChainRuntime.h, AcoUNetRuntime.h) on Windows' software renderer: when they are used and when not, and that no
// picture is shown that differs from the ordinary kernels'. Neither AMD's driver nor its matrix cores are here. stand_in.hlsl does what the machine code does,
// from the constants that the chain gives it, and this test takes the driver's place. The ordinary kernels are the emulated ones of GenerateXeFgUNetChain.ps1.
// aco_unet_test.cpp runs the machine code itself.
//
// usage: aco_chain_test <folder with unet_chain\, which it adds to> <aco_unet.bin> <stand_in.hlsl> [group]
// "ways" is not among the groups without that name: there the driver takes the kernels with their root signature, too.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <Windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "MfgPort/Wmma/MfgUNetChainRuntime.h"
#include "../../tools/D3D12Dynamic.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <vector>

using namespace xefg_unet_chain;
using xefg_aco::Mode;
using xefg_aco::Refusal;
using xefg_aco::Stage;

namespace
{

[[noreturn]] void Fail(const std::string& what)
{
	std::printf("FAIL %s\n", what.c_str());
	std::fflush(stdout);
	std::_Exit(1);
}
void Check(bool ok, const std::string& what)
{
	if (!ok)
		Fail(what);
}
void Ok(HRESULT hr, const char* what)
{
	char number[16];
	std::snprintf(number, sizeof(number), " 0x%08lX", static_cast<unsigned long>(hr));
	Check(SUCCEEDED(hr), std::string(what) + number);
}

constexpr uint32_t kBaseW = 192u, kBaseH = 128u, kPictureW = 187u, kPictureH = 107u;
const xefg_aco::Chip kChip = xefg_aco::ChipOf(0x1002u, 0x7550u);

ComPtr<ID3D12Device> device;
ComPtr<ID3D12CommandQueue> queue;
ComPtr<ID3D12CommandAllocator> allocator;
ComPtr<ID3D12GraphicsCommandList> list;
ComPtr<ID3D12Fence> fence;
ComPtr<ID3D12DescriptorHeap> heap;
ComPtr<ID3D12RootSignature> hostRoot, standInRoot;
ComPtr<ID3D12Resource> input, output, outputBack, nothing;
HANDLE event = nullptr;
uint64_t fenceValue = 0u;
UINT increment = 0u;
std::vector<uint8_t> packFile;
xefg_aco::Pack pack;

// ---- In the driver's place ------------------------------------------------------------------------------------------------------------------

struct StandIn
{
	ComPtr<ID3D12PipelineState> pipeline;
	uint32_t step = 0u;
};
StandIn standIns[xefg_aco::kSteps + xefg_aco::kSwept.size()]; // the last ones for the steps' other kernels (SweepOf), which write the same
std::map<ID3D12PipelineState*, xefg_aco::Kernel> kernels; // the pipelines that were handed out
std::vector<ComPtr<ID3D12PipelineState>> handedOut;

int refuseAt = -1;               // the pipeline that isn't made
uint32_t wrong = 0u, wrongStep = 99u; // stand_in.hlsl's WRONG, and of which step
uint32_t wrongSweep = 0u;        // as wrong, of the other kernels of kSwept
uint32_t slowOrdinary = 1u, slowSwept = 1u; // how often a kernel runs: XeFG's, and those of kSwept that aren't the other ones
bool refuseSweep = false;
bool mayBegin = true;
uint32_t settled = 0u;
// Of the picture that is recorded
uint32_t acoRuns = 0u, ordinaryRuns = 0u;
uint64_t ordinaryGroups = 0u; // of a picture, which tells one set of tiles from another
std::string chainLogs;
uint32_t acoSteps = 0u, sweptSteps = 0u; // a bit for each
// No list may have two kernels' first runs in it (AcoFirstRun.h). A pipeline that is made again is new
std::set<xefg_aco::Kernel> through;
std::vector<xefg_aco::Kernel> firstRuns; // in this list
std::string lastLog, logs;

uint32_t StepOf(xefg_aco::Kernel kernel)
{
	for (uint32_t step = 0u; step < xefg_aco::kSteps; ++step)
		if (xefg_aco::KernelOf(kChip.family, step, kBaseW) == kernel || xefg_aco::SweepOf(step) == kernel)
			return step;
	Fail("a kernel that this size doesn't use");
}

bool Sweeps(xefg_aco::Kernel kernel) { return xefg_aco::SweepOf(StepOf(kernel)) == kernel; }

ComPtr<ID3DBlob> Compile(const std::wstring& file, const std::vector<D3D_SHADER_MACRO>& defines)
{
	ComPtr<ID3DBlob> code, errors;
	const HRESULT hr = D3DCompileFromFile(file.c_str(), defines.data(), nullptr, "main", "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, code.GetAddressOf(), errors.GetAddressOf());
	if (FAILED(hr))
		Fail("stand_in.hlsl: " + (errors ? std::string(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize()) : std::to_string(hr)));
	return code;
}

HRESULT Make(ID3D12Device* d, const xefg_aco::Chip& chip, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** made) noexcept
{
	*made = nullptr;
	Check(d == device.Get() && chip.machine == kChip.machine, "what the driver is asked for");
	for (uint32_t k = 0u; k < xefg_aco::kKernels; ++k)
	{
		const auto object = pack.Find(static_cast<xefg_aco::Kernel>(k), chip.machine);
		if (object.elf.size() != elf.size() || std::memcmp(object.elf.data(), elf.data(), elf.size()) != 0)
			continue;
		Check(threads == object.threads, "how many threads the driver is told: " + std::to_string(threads));
		if (static_cast<int>(handedOut.size()) == refuseAt)
			return E_FAIL;
		const auto kernel = static_cast<xefg_aco::Kernel>(k);
		if (Sweeps(kernel) && refuseSweep)
			return E_FAIL;
		auto& pipeline = standIns[!Sweeps(kernel) ? StepOf(kernel) : StepOf(kernel) == xefg_aco::kSwept[0] ? xefg_aco::kSteps : xefg_aco::kSteps + 1u].pipeline;
		kernels[pipeline.Get()] = kernel;
		through.erase(kernel);
		handedOut.push_back(pipeline);
		*made = pipeline.Get();
		(*made)->AddRef();
		return S_OK;
	}
	Fail("an ELF that isn't in the file");
}

// With the root signature (AcoUNetD3d12.h, Way). The others don't have this one: there amdxc64.dll is asked, which isn't here
enum class Root { Takes, Refuses, Ignores }; // Ignores: a pipeline of the empty shader, without the kernel
Root rootWay = Root::Takes;
uint32_t rooted = 0u;
bool alone = false;
HRESULT MakeRooted(ID3D12Device* d, const xefg_aco::Chip& chip, ID3D12RootSignature* root, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** made) noexcept
{
	Check(root != nullptr && threads == xefg_aco::kShellThreads, "a kernel without its root signature");
	++rooted;
	*made = nullptr;
	if (rootWay == Root::Refuses)
		return E_INVALIDARG;
	if (rootWay == Root::Takes)
		return Make(d, chip, elf, threads, made);
	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = root;
	desc.CS = { xefg_aco::kShell, sizeof(xefg_aco::kShell) };
	return d->CreateComputePipelineState(&desc, IID_PPV_ARGS(made));
}

// The list's calls, as the chain makes them. While one of the kernels is set, its constants are read as the machine code reads them
xefg_aco::Kernel current = xefg_aco::Kernel::Count;

D3D12_GPU_VIRTUAL_ADDRESS BufferAt(const uint32_t* words, uint32_t used, uint32_t slot)
{
	const uint32_t* const d = words + 16u + 4u * slot;
	Check(used >= 20u + 4u * slot && d[3] == kChip.Format() && d[2] != 0u, "a buffer's descriptor");
	return d[0] | uint64_t(d[1]) << 32u;
}

void STDMETHODCALLTYPE SetRoot(ID3D12GraphicsCommandList* l, ID3D12RootSignature* rs) { l->SetComputeRootSignature(rs); }
void STDMETHODCALLTYPE SetPipeline(ID3D12GraphicsCommandList* l, ID3D12PipelineState* pso)
{
	const auto it = kernels.find(pso);
	current = it == kernels.end() ? xefg_aco::Kernel::Count : it->second;
	if (current != xefg_aco::Kernel::Count)
		l->SetComputeRootSignature(standInRoot.Get());
	l->SetPipelineState(pso);
}
void STDMETHODCALLTYPE SetTable(ID3D12GraphicsCommandList* l, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h) { l->SetComputeRootDescriptorTable(i, h); }
void STDMETHODCALLTYPE SetConstants(ID3D12GraphicsCommandList* l, UINT i, UINT n, const void* data, UINT at)
{
	if (current == xefg_aco::Kernel::Count)
		return l->SetComputeRoot32BitConstants(i, n, data, at);
	const uint32_t step = StepOf(current);
	const auto* const given = static_cast<const uint32_t*>(data);
	Check(i == 0u && at == 0u && n <= 48u, "the constants' place");
	uint32_t words[48]{};
	std::copy_n(given, n, words);
	Check(words[47] == 0u, "a constant that has no meaning");
	words[47] = Sweeps(current) ? wrongSweep : step == wrongStep ? wrong : 0u;
	l->SetComputeRoot32BitConstants(0u, 48u, words, 0u);
	const bool last = step == xefg_aco::kLastStep, up = step == 5u || step == 7u || step == 9u;
	const auto none = nothing->GetGPUVirtualAddress();
	l->SetComputeRootShaderResourceView(5u, BufferAt(given, n, last ? 1u : 0u));
	l->SetComputeRootShaderResourceView(6u, BufferAt(given, n, last ? 2u : 1u));
	l->SetComputeRootUnorderedAccessView(7u, last ? none : BufferAt(given, n, 2u));
	l->SetComputeRootUnorderedAccessView(8u, step == 0u ? none : BufferAt(given, n, last ? 0u : 3u));
	l->SetComputeRootUnorderedAccessView(9u, up ? BufferAt(given, n, 4u) : none);
}
void STDMETHODCALLTYPE SetCbv(ID3D12GraphicsCommandList* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS va) { l->SetComputeRootConstantBufferView(i, va); }
void STDMETHODCALLTYPE SetSrv(ID3D12GraphicsCommandList* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS va) { l->SetComputeRootShaderResourceView(i, va); }
void STDMETHODCALLTYPE SetUav(ID3D12GraphicsCommandList* l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS va) { l->SetComputeRootUnorderedAccessView(i, va); }
void STDMETHODCALLTYPE Dispatch(ID3D12GraphicsCommandList* l, UINT x, UINT y, UINT z)
{
	const bool aco = current != xefg_aco::Kernel::Count;
	aco ? ++acoRuns : ++ordinaryRuns;
	if (!aco)
		ordinaryGroups += uint64_t{ x } * y * z;
	uint32_t times = slowOrdinary;
	if (aco)
	{
		// The stand-in has other groups than the machine code
		const uint32_t step = StepOf(current);
		acoSteps |= 1u << step;
		if (!through.contains(current))
			firstRuns.push_back(current);
		sweptSteps |= Sweeps(current) ? 1u << step : 0u;
		times = xefg_aco::SweepOf(step) != xefg_aco::Kernel::Count && !Sweeps(current) ? slowSwept : 1u;
		x = (kBaseW + 7u) / 8u, y = (kBaseH + 7u) / 8u, z = kUNetDefs[step].cout / 16u;
	}
	for (uint32_t i = 0u; i < times; ++i)
		l->Dispatch(x, y, z);
}

// ---- The graphics card ----------------------------------------------------------------------------------------------------------------------

ComPtr<ID3D12Resource> Buffer(uint64_t bytes, D3D12_HEAP_TYPE type)
{
	D3D12_HEAP_PROPERTIES properties{};
	properties.Type = type;
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	d.Width = bytes;
	d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
	d.SampleDesc.Count = 1u;
	d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	d.Flags = type == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
	ComPtr<ID3D12Resource> made;
	Ok(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &d, type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST :
		type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(made.GetAddressOf())), "a buffer");
	return made;
}

ComPtr<ID3D12Resource> Texture(uint32_t w, uint32_t h, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state)
{
	D3D12_HEAP_PROPERTIES properties{};
	properties.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	d.Width = w;
	d.Height = h;
	d.DepthOrArraySize = d.MipLevels = 1u;
	d.Format = DXGI_FORMAT_R32G32B32A32_UINT;
	d.SampleDesc.Count = 1u;
	d.Flags = flags;
	ComPtr<ID3D12Resource> made;
	Ok(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(made.GetAddressOf())), "a texture");
	return made;
}

void Move(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
	list->ResourceBarrier(1u, &b);
}

void Open()
{
	Ok(allocator->Reset(), "the allocator");
	Ok(list->Reset(allocator.Get(), nullptr), "the list");
	ID3D12DescriptorHeap* const heaps[]{ heap.Get() };
	list->SetDescriptorHeaps(1u, heaps);
}
void Run()
{
	Ok(list->Close(), "a list that is wrong");
	ID3D12CommandList* const lists[]{ list.Get() };
	queue->ExecuteCommandLists(1u, lists);
	Ok(queue->Signal(fence.Get(), ++fenceValue), "Signal");
	Ok(fence->SetEventOnCompletion(fenceValue, event), "SetEventOnCompletion");
	Check(WaitForSingleObject(event, 60000u) == WAIT_OBJECT_0, "the graphics card hangs");
	Ok(device->GetDeviceRemovedReason(), "the device was removed");
	Check(firstRuns.size() <= 1u, std::to_string(firstRuns.size()) + " kernels in one list that never ran before");
	through.insert(firstRuns.begin(), firstRuns.end());
	firstRuns.clear();
}

D3D12_CPU_DESCRIPTOR_HANDLE Cpu(UINT i) { auto h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * increment; return h; }
uint64_t Gpu(UINT i) { return heap->GetGPUDescriptorHandleForHeapStart().ptr + uint64_t(i) * increment; }

uint32_t rng = 0x5EED1234u;
uint32_t Random() { return (rng = rng * 1664525u + 1013904223u) >> 8u; }

void Upload(ID3D12Resource* to, const void* data, size_t bytes, std::vector<ComPtr<ID3D12Resource>>& keep)
{
	auto from = Buffer(bytes, D3D12_HEAP_TYPE_UPLOAD);
	void* at = nullptr;
	Ok(from->Map(0u, nullptr, &at), "Map");
	std::memcpy(at, data, bytes);
	from->Unmap(0u, nullptr);
	list->CopyResource(to, from.Get());
	keep.push_back(std::move(from));
}

D3D12_PLACED_SUBRESOURCE_FOOTPRINT print{};
std::vector<ComPtr<ID3D12Resource>> weights;

void MakeEverything(const std::filesystem::path& folder, const std::wstring& hlsl)
{
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter> warp;
	Ok(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())), "DXGI");
	Ok(factory->EnumWarpAdapter(IID_PPV_ARGS(warp.GetAddressOf())), "WARP");
	Ok(d3d12dyn::CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(device.GetAddressOf())), "the device");
	const D3D12_COMMAND_QUEUE_DESC q{};
	Ok(device->CreateCommandQueue(&q, IID_PPV_ARGS(queue.GetAddressOf())), "the queue");
	Ok(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(allocator.GetAddressOf())), "the allocator");
	Ok(device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(list.GetAddressOf())), "the list");
	Ok(list->Close(), "Close");
	Ok(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(fence.GetAddressOf())), "the fence");
	event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	const D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 128u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
	Ok(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(heap.GetAddressOf())), "the heap");
	increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

	// The stand-ins' root signature: MakeRoot's, and the buffers
	{
		D3D12_ROOT_PARAMETER p[10]{};
		D3D12_DESCRIPTOR_RANGE r[4]{};
		p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		p[0].Constants.Num32BitValues = 48u;
		for (UINT i = 0u; i < 4u; ++i)
		{
			r[i] = { i == 3u ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1u, i == 3u ? 0u : i, 0u, 0u };
			p[i + 1u].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
			p[i + 1u].DescriptorTable = { 1u, &r[i] };
		}
		for (UINT i = 5u; i < 10u; ++i)
		{
			p[i].ParameterType = i < 7u ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_UAV;
			p[i].Descriptor.ShaderRegister = i < 7u ? i + 3u : i + 1u;
		}
		const auto make = [](UINT n, const D3D12_ROOT_PARAMETER* all, ComPtr<ID3D12RootSignature>& made) {
			const D3D12_ROOT_SIGNATURE_DESC d{ n, all, 0u, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
			ComPtr<ID3DBlob> blob, error;
			Ok(d3d12dyn::SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, blob.GetAddressOf(), error.GetAddressOf()), "a root signature");
			Ok(device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(made.GetAddressOf())), "a root signature");
		};
		make(10u, p, standInRoot);
		make(0u, nullptr, hostRoot);
	}
	for (uint32_t place = 0u; place < std::size(standIns); ++place)
	{
		const uint32_t step = place < kUNetSteps ? place : xefg_aco::kSwept[place - kUNetSteps];
		const std::string s = std::to_string(step), in = std::to_string(kUNetDefs[step].cin), out = std::to_string(kUNetDefs[step].cout), lo = "(" + std::to_string(kUNetDefs[step].lo) + ")";
		const auto code = Compile(hlsl, { { "STEP", s.c_str() }, { "CIN", in.c_str() }, { "COUT", out.c_str() }, { "LO", lo.c_str() }, { nullptr, nullptr } });
		D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
		d.pRootSignature = standInRoot.Get();
		d.CS = { code->GetBufferPointer(), code->GetBufferSize() };
		Ok(device->CreateComputePipelineState(&d, IID_PPV_ARGS(standIns[place].pipeline.GetAddressOf())), "a stand-in");
	}
	{
		const auto code = Compile(hlsl, { { "SELF_TEST", "1" }, { nullptr, nullptr } });
		std::ofstream out(folder / L"unet_chain" / L"WaveMatrixSelfTest_rdna4.dxil", std::ios::binary | std::ios::trunc);
		out.write(static_cast<const char*>(code->GetBufferPointer()), static_cast<std::streamsize>(code->GetBufferSize()));
		Check(static_cast<bool>(out), "the self-test's file");
	}

	nothing = Buffer(65536u, D3D12_HEAP_TYPE_DEFAULT);
	input = Texture(kBaseW, kBaseH, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
	output = Texture(kPictureW, kPictureH, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	const auto od = output->GetDesc(), id = input->GetDesc();
	UINT64 bytes = 0u;
	device->GetCopyableFootprints(&od, 0u, 1u, 0u, &print, nullptr, nullptr, &bytes);
	outputBack = Buffer(bytes, D3D12_HEAP_TYPE_READBACK);

	Open();
	std::vector<ComPtr<ID3D12Resource>> keep;
	{
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
		device->GetCopyableFootprints(&id, 0u, 1u, 0u, &fp, nullptr, nullptr, &bytes);
		auto from = Buffer(bytes, D3D12_HEAP_TYPE_UPLOAD);
		uint8_t* at = nullptr;
		Ok(from->Map(0u, nullptr, reinterpret_cast<void**>(&at)), "Map");
		for (uint64_t i = 0u; i < bytes; ++i)
			at[i] = static_cast<uint8_t>(Random());
		from->Unmap(0u, nullptr);
		D3D12_TEXTURE_COPY_LOCATION src{ from.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }, dst{ input.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		src.PlacedFootprint = fp;
		list->CopyTextureRegion(&dst, 0u, 0u, 0u, &src, nullptr);
		keep.push_back(std::move(from));
		Move(input.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	}
	for (uint32_t i = 0u; i < kUNetSteps; ++i)
	{
		const auto& d = kUNetDefs[i];
		std::vector<uint8_t> w(size_t(d.cout) * 9u * d.cin);
		for (auto& b : w)
			b = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(Random() & 0xFFu) % 63 - 31));
		std::vector<float> scale(d.cout), bias(d.cout);
		for (uint32_t c = 0u; c < d.cout; ++c)
		{
			// A power of two: the same float whether a product and a sum are rounded once or twice
			scale[c] = 16.0f * std::exp2(std::floor(std::log2(1.0f / (float(d.cin) * 144.0f) * (0.5f + float(Random() & 255u) / 255.0f))));
			bias[c] = float(static_cast<int>(Random() & 63u) - 32) * 0.25f;
		}
		const std::pair<const void*, size_t> parts[]{ { w.data(), w.size() }, { scale.data(), scale.size() * 4u }, { bias.data(), bias.size() * 4u } };
		for (UINT k = 0u; k < 3u; ++k)
		{
			auto b = Buffer(parts[k].second, D3D12_HEAP_TYPE_DEFAULT);
			Upload(b.Get(), parts[k].first, parts[k].second, keep);
			D3D12_SHADER_RESOURCE_VIEW_DESC v{};
			v.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
			v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			v.Buffer.NumElements = static_cast<UINT>(parts[k].second / 16u);
			v.Buffer.StructureByteStride = 16u;
			device->CreateShaderResourceView(b.Get(), &v, Cpu(40u + i * 3u + k));
			weights.push_back(std::move(b));
		}
	}
	Run();
	// Table 0: XeFG's input. Table 4: what step 11 has, of which the second is the skip and the third the output
	D3D12_SHADER_RESOURCE_VIEW_DESC s{};
	s.Format = DXGI_FORMAT_R32G32B32A32_UINT;
	s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	s.Texture2D.MipLevels = 1u;
	for (const UINT i : { 0u, 4u, 5u })
		device->CreateShaderResourceView(input.Get(), &s, Cpu(i));
	D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
	u.Format = DXGI_FORMAT_R32G32B32A32_UINT;
	u.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	device->CreateUnorderedAccessView(output.Get(), nullptr, &u, Cpu(6u));
}

// ---- XeFG ------------------------------------------------------------------------------------------------------------------------------------

Runtime& runtime = *new Runtime;
int32_t scale = 0;
bool deepReuse = false, deepTaken = false;
const auto context = reinterpret_cast<xefgd_handle_t>(uintptr_t(0x1000));

xefg_deep_reuse::Layers TakeDeep(uint32_t, uint32_t) noexcept
{
	if (!deepReuse)
		return {};
	const xefg_deep_reuse::Layers l{ 1u, deepTaken };
	deepTaken = !deepTaken;
	return l;
}

// Beside the whole U-Net, in the same list and before it, one at this part of the size, as for a frame at the side (SetUNetSideHalf). Its picture is written over
int32_t sideScale = 0;

// The U-Net's twelve steps. True: the chain made them
bool UNet(int32_t atScale, bool side)
{
	ComputeRootState host;
	host.rootSig = hostRoot.Get();
	FrameCapture cap;
	uint32_t w = kBaseW, h = kBaseH, taken = 0u;
	for (uint32_t i = 0u; i < kUNetSteps; ++i)
	{
		const auto& d = kUNetDefs[i];
		if (d.kind == UNetKind::Up)
		{
			const uint32_t by = 1u << static_cast<uint32_t>(d.skip + 1);
			w = (kPictureW + by - 1u) / by, h = (kPictureH + by - 1u) / by;
		}
		const uint64_t in = Gpu(i == 11u ? 4u : 0u), parameters = Gpu(40u + i * 3u);
		if (runtime.OnPreDispatch(context, 16, list.Get(), d.layerIdx, w, h, in, parameters, host, nullptr, atScale, side, cap))
			++taken;
		else
			runtime.OnPostDispatch(context, 16, list.Get(), host, nullptr, cap);
		if (d.kind == UNetKind::Pool)
			w = (w + 1u) / 2u, h = (h + 1u) / 2u;
	}
	Check(taken == 0u || taken == kUNetSteps, "half a U-Net");
	return taken != 0u;
}

// A picture. True: the chain made it
bool Picture(std::vector<uint8_t>* shown = nullptr)
{
	acoRuns = ordinaryRuns = acoSteps = sweptSteps = 0u, ordinaryGroups = 0u;
	Open();
	runtime.TickBeforeExecute(list.Get());
	bool taken = true;
	if (sideScale != 0)
	{
		taken = UNet(sideScale, true);
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		list->ResourceBarrier(1u, &b);
	}
	taken = UNet(scale, false) && taken;
	Move(output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
	D3D12_TEXTURE_COPY_LOCATION src{ output.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, dst{ outputBack.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
	dst.PlacedFootprint = print;
	list->CopyTextureRegion(&dst, 0u, 0u, 0u, &src, nullptr);
	Move(output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	Run();
	if (shown)
	{
		const uint8_t* at = nullptr;
		Ok(outputBack->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&at))), "Map");
		shown->resize(size_t(kPictureW) * kPictureH * 16u);
		for (uint32_t y = 0u; y < kPictureH; ++y)
			std::memcpy(shown->data() + size_t(y) * kPictureW * 16u, at + size_t(y) * print.Footprint.RowPitch, size_t(kPictureW) * 16u);
		outputBack->Unmap(0u, nullptr);
	}
	return taken;
}

std::vector<uint8_t> ordinary; // the picture that every one has to be

void Install(const std::filesystem::path& folder, bool ways = false, UNetArch arch = UNetArch::Rdna4, int smallTiles = 0)
{
	RuntimeCallbacks cb;
	cb.log = [](const char* stage, const std::string& fields) noexcept {
		std::printf("  %s {%s}\n", stage, fields.c_str());
		if (std::strcmp(stage, "aco_unet") == 0)
			lastLog = fields, logs += fields + "\n";
		else
			chainLogs += fields + "\n";
	};
	cb.takeDeepLayers = &TakeDeep;
	cb.setRootSig = &SetRoot, cb.setPso = &SetPipeline, cb.setRootTable = &SetTable, cb.setRootConsts = &SetConstants, cb.setRootCbv = &SetCbv, cb.setRootSrv = &SetSrv,
	cb.setRootUav = &SetUav, cb.dispatch = &Dispatch;
	cb.aco.chip = kChip;
	cb.aco.make = &Make;
	if (ways)
		cb.aco.withRoot = &MakeRooted;
	cb.aco.alone = []() noexcept { return alone; };
	cb.aco.begin = []() noexcept { return mayBegin; };
	cb.aco.settled = []() noexcept { ++settled; };
	Check(runtime.Install(device.Get(), folder, arch, true, arch, UNetChainEnvMode::Default, false, 0, 0, smallTiles, cb, kPictureW * 2u, kPictureH * 2u), "Install");
	for (uint32_t i = 0u; i < 6000u && !runtime.Ready(); ++i)
	{
		Picture();
		Check(runtime.InstallState() != ChainInstallState::Unavailable, "the ordinary chain isn't there");
		Sleep(20u);
	}
	Check(runtime.Ready(), "the ordinary chain doesn't get ready");
}

// The next pictures come from an XeFG that is new
void Anew(int32_t atScale = 0, bool deep = false)
{
	runtime.OnContextDestroyed(context);
	scale = atScale, deepReuse = deep, deepTaken = false;
	wrong = wrongSweep = 0u, wrongStep = 99u, slowOrdinary = slowSwept = 1u, refuseSweep = false;
	for (uint32_t i = 0u; i < 4u && !Picture(); ++i) {}
	Check(Picture(&ordinary) && acoRuns == 0u, "the ordinary picture");
}

// Pictures until it's there, each of which has to be the ordinary one
uint32_t Until(Stage stage, uint32_t most, const std::string& what)
{
	std::vector<uint8_t> shown;
	double longest = 0.0;
	for (uint32_t i = 1u; i <= most; ++i)
	{
		const auto began = std::chrono::steady_clock::now();
		Check(Picture(&shown), what + ": the chain stopped");
		longest = (std::max)(longest, std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
		Check(shown == ordinary, what + ": picture " + std::to_string(i) + " is another one");
		if (runtime.Aco().stage == stage)
			return i;
	}
	Fail(what + ": not after " + std::to_string(most) + " pictures, but stage " + std::to_string(static_cast<int>(runtime.Aco().stage)) + ", the longest picture " +
		std::to_string(longest) + " s, " + lastLog);
}
void Same(uint32_t pictures, uint32_t steps, const std::string& what)
{
	std::vector<uint8_t> shown;
	for (uint32_t i = 0u; i < pictures; ++i)
	{
		Check(Picture(&shown) && shown == ordinary, what + ": another picture");
		Check((acoSteps & steps) == steps && (steps != 0u || acoRuns == 0u), what + ": steps " + std::to_string(acoSteps));
	}
}
void Refuses(Refusal why, uint32_t most, const std::string& what)
{
	const uint32_t after = Until(Stage::Refused, most, what);
	Check(runtime.Aco().refusal == why, what + ": refused as " + xefg_aco::NameOf(runtime.Aco().refusal));
	Same(3u, 0u, what);
	std::printf("PASS %s: refused after %u pictures\n", what.c_str(), after);
}
void Uses(uint32_t steps, uint32_t most, const std::string& what)
{
	const uint32_t after = Until(Stage::On, most, what);
	Same(3u, steps, what);
	std::printf("PASS %s: in use after %u pictures\n", what.c_str(), after);
}
void Want(Mode mode) { runtime.WantAco(mode); }
// Until the log says it, from that place in it on, while every picture is the ordinary one and ACO's kernels stay in use
void Says(const char* what, uint32_t most, const std::string& why, size_t from = logs.size())
{
	std::vector<uint8_t> shown;
	uint32_t i = 0u;
	for (; i < most && logs.find(what, from) == std::string::npos; ++i)
	{
		Check(Picture(&shown) && shown == ordinary, why + ": picture " + std::to_string(i) + " is another one");
		Check((acoSteps & 0xFFFu) == 0xFFFu && runtime.Aco().stage == Stage::On, why + ": they aren't in use any more, " + lastLog);
	}
	Check(i < most, why + ": not after " + std::to_string(most) + " pictures, " + lastLog);
	std::printf("PASS %s: after %u pictures\n", why.c_str(), i);
}

void Answers(const std::filesystem::path& folder)
{
	// Off: nothing of theirs is made or recorded
	Anew();
	const uint32_t usual = ordinaryRuns;
	Same(5u, 0u, "off");
	Check(handedOut.empty() && ordinaryRuns == usual && logs.empty() && runtime.Aco().stage == Stage::Off, "off, but something was done");
	std::printf("PASS off: %u dispatches a picture, none of theirs\n", usual);

	const auto file = folder / L"unet_chain" / L"aco" / L"aco_unet.bin";
	const auto write = [&](size_t change) {
		auto bytes = packFile;
		if (change < bytes.size())
			bytes[change] ^= 1u;
		std::ofstream(file, std::ios::binary | std::ios::trunc).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	};
	std::filesystem::remove(file);
	Want(Mode::Keep);
	Refuses(Refusal::Files, 1u, "no file");
	write(packFile.size() / 2u);
	runtime.TryAcoAgain();
	Refuses(Refusal::Files, 1u, "a file with one bit wrong");
	write(~size_t(0));
	mayBegin = false;
	runtime.TryAcoAgain();
	Refuses(Refusal::Crashed, 1u, "a game that crashed on them before");
	Check(settled == 0u && handedOut.empty(), "a kernel was made after a crash");
	mayBegin = true;
	refuseAt = 7;
	runtime.TryAcoAgain();
	Refuses(Refusal::Driver, 9u, "a kernel that the driver doesn't take");
	Check(handedOut.size() == 7u && settled == 1u, "more than one pipeline a picture");
	refuseAt = -1;
	runtime.TryAcoAgain();
	Uses(0xFFFu, 200u, "the same kernels");
	Check(handedOut.size() == 13u, "a pipeline was made twice"); // and the first of the two that go row by row

	// Off and on again while it runs
	Want(Mode::Off);
	Same(2u, 0u, "switched off");
	Want(Mode::Keep);
	Same(2u, 0xFFFu, "switched on again");

	// They stay in use while their steps are compared again
	Same(700u, 0xFFFu, "700 pictures");
	Check(runtime.Aco().stage == Stage::On && logs.find("different_once", logs.rfind("\"state\":\"same\"")) == std::string::npos, "a step that is right was taken for wrong: " + lastLog);
	std::printf("PASS 700 pictures more, and nothing is wrong\n");

	// Later on they go wrong. That is seen, if not at once
	wrong = 2u, wrongStep = 6u;
	uint32_t after = 0u;
	for (; after < 4000u && runtime.Aco().stage == Stage::On; ++after)
		Picture();
	wrong = 0u;
	Check(runtime.Aco().stage == Stage::Refused && runtime.Aco().refusal == Refusal::Different && lastLog.find("\"in_use\":true") != std::string::npos && lastLog.find("\"step\":6,") != std::string::npos,
		"a step that goes wrong later isn't found: " + lastLog);
	Same(3u, 0u, "after it went wrong");
	std::printf("PASS a step that goes wrong later: found after %u pictures\n", after);

	// The steps' other kernels: one that is wrong, or that the driver doesn't take, and only these are given up
	for (const bool refused : { false, true })
	{
		if (refused)
			Install(folder);
		Anew();
		wrongSweep = refused ? 0u : 2u, refuseSweep = refused;
		const size_t from = logs.size(); // a refusal comes with the first picture that they are in use for
		runtime.TryAcoAgain();
		Uses(0xFFFu, 200u, "before the other kernels");
		Says(refused ? "\"row_by_row_off\",\"reason\":\"driver\",\"step\":1" : "\"row_by_row_off\",\"reason\":\"different\",\"step\":1", 200u, refused ? "another kernel that the driver doesn't take" : "another kernel that is wrong", from);
		Same(50u, 0xFFFu, "without the other kernels");
		Check(sweptSteps == 0u && runtime.Aco().done == 0u, "another kernel is in use after it was given up");
	}
	Install(folder);

	const auto differs = [&](uint32_t how, uint32_t step, const std::string& what, const char* says) {
		Anew();
		wrong = how, wrongStep = step;
		runtime.TryAcoAgain();
		Refuses(Refusal::Different, 200u, what);
		Check(lastLog.find("\"step\":" + std::to_string(step) + ",") != std::string::npos && lastLog.find(says) == std::string::npos, what + ": " + lastLog);
	};
	differs(1u, 0u, "step 0 writes nothing", "\"not_written\":0,");
	differs(1u, 11u, "step 11 writes nothing", "\"not_written\":0,");
	differs(2u, 3u, "one wrong byte in step 3", "\"wrong\":0,");
	differs(2u, 5u, "one wrong byte in step 5", "\"wrong\":0,");
	differs(2u, 11u, "one wrong byte in step 11", "\"wrong\":0,");
	differs(3u, 8u, "step 8 writes beside the picture", "\"outside\":0,");
}

void Sizes(const std::filesystem::path& folder)
{
	// Two sizes in one list, whose kernels are all new: no list has the first run of two (Run)
	Want(Mode::Off);
	handedOut.clear(), logs.clear();
	Install(folder);
	sideScale = 1;
	Anew();
	Want(Mode::Keep);
	Uses(0xFFFu, 400u, "the whole U-Net and one at a part of the size in one list");
	Check(acoRuns >= 22u, "the one at a part of the size doesn't use them: " + std::to_string(acoRuns) + " runs");
	const auto firsts = [] {
		size_t n = 0u;
		for (size_t at = 0u; (at = logs.find("\"first_run\"", at)) != std::string::npos; ++at)
			++n;
		return n;
	};
	// One of the steps' other kernels (SweepOf) may just have been made
	for (uint32_t i = 0u; i < 50u && firsts() != handedOut.size(); ++i)
		(void)Picture();
	Check(firsts() == handedOut.size() && handedOut.size() >= 12u, "each kernel's first run is waited for once: " + std::to_string(firsts()) + " of " + std::to_string(handedOut.size()));
	sideScale = 0;
	// At a part of the size the first and the last step stay XeFG's own shaders
	for (const int32_t s : { 1, 2 })
	{
		Want(Mode::Off);
		Anew(s);
		Want(Mode::Keep);
		Uses(0x7FEu, 200u, "the U-Net at size " + std::to_string(s));
		Check((acoSteps & 0x801u) == 0u, "the first or the last step at a part of the size");
	}
	// Every second picture leaves the inner layers out
	Want(Mode::Off);
	Anew(0, true);
	Want(Mode::Keep);
	Uses(0xF83u, 300u, "inner layers for every second picture");
	Picture();
	const uint32_t one = acoSteps;
	Picture();
	Check((one | acoSteps) == 0xFFFu && (one & acoSteps) == 0xF83u, "the inner layers aren't left out");
}

void Times()
{
	Want(Mode::Off);
	Anew();
	slowOrdinary = 4u;
	Want(Mode::Trial);
	Until(Stage::Measuring, 200u, "the comparison before the race");
	Uses(0xFFFu, 900u, "they are faster");
	Check(runtime.Aco().gain > 0.2f, "by how much: " + lastLog);
	// Then two steps' other kernels, one behind the other: these are faster here, and stay
	slowSwept = 3u;
	Says("\"row_by_row\",\"step\":1,\"answer\":\"faster\"", 900u, "step 1 row by row is faster");
	Says("\"row_by_row\",\"step\":10,\"answer\":\"faster\"", 900u, "step 10 row by row is faster");
	Same(20u, 0xFFFu, "both are in use");
	Check(sweptSteps == (1u << 1u | 1u << 10u) && runtime.Aco().done == 2u, "two steps go row by row: " + std::to_string(sweptSteps));
	Want(Mode::Off);
	Anew();
	// The stand-in takes Windows' software renderer about twice as long as XeFG's own kernels as it is. Four times that is more than a second, which
	// KernelTrial takes for no time at all
	Want(Mode::Trial);
	const uint32_t after = Until(Stage::Slower, 1100u, "they are slower");
	Check(runtime.Aco().gain < -0.2f, "by how much: " + lastLog);
	Same(5u, 0u, "they are slower");
	std::printf("PASS they are slower: %u pictures, %s\n", after, lastLog.c_str());
}

// With the root signature or without, and back to without it
void Ways(const std::filesystem::path& folder)
{
	const auto start = [&](Root how, bool withoutIt) {
		Want(Mode::Off);
		rootWay = how, alone = withoutIt, rooted = 0u;
		handedOut.clear(), logs.clear();
		Install(folder, true);
		Anew();
		Want(Mode::Keep);
	};
	const auto says = [](const char* what) { return logs.find(what) != std::string::npos; };

	start(Root::Takes, false);
	Uses(0xFFFu, 200u, "with the root signature");
	Check(rooted == 13u && handedOut.size() == 13u && says("\"with_root_signature\":true") && !says("different"), "with the root signature: " + logs);

	start(Root::Refuses, false);
	Uses(0xFFFu, 200u, "a driver that doesn't take the root signature");
	Check(rooted == 1u && handedOut.size() == 13u && says("\"state\":\"without_root_signature\",\"kernel\":0,\"hr\":\"0x80070057\"") && says("\"with_root_signature\":false"),
		"it's asked once: " + logs);

	start(Root::Ignores, false);
	Uses(0xFFFu, 300u, "a driver that makes a pipeline of the empty shader");
	Check(rooted == 12u && handedOut.size() == 13u && says("\"state\":\"different_with_root_signature\"") && !says("\"not_written\":0,") && says("\"with_root_signature\":false"),
		"what the empty shader didn't write: " + logs);

	start(Root::Ignores, false);
	wrong = 2u, wrongStep = 4u;
	Refuses(Refusal::Different, 400u, "wrong both ways");
	Check(rooted == 12u && handedOut.size() == 12u && lastLog.find("\"step\":4,") != std::string::npos, "wrong both ways: " + logs);

	start(Root::Takes, true);
	Uses(0xFFFu, 200u, "after a crash");
	Check(rooted == 0u && handedOut.size() == 13u && says("\"with_root_signature\":false"), "after a crash the root signature stays away: " + logs);
}

std::string Differs(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b)
{
	size_t count = 0u, first = a.size();
	int most = 0;
	for (size_t i = 0u; i < a.size(); ++i)
		if (a[i] != b[i])
		{
			++count, first = (std::min)(first, i);
			most = (std::max)(most, std::abs(int(int8_t(a[i])) - int(int8_t(b[i]))));
		}
	if (count == 0u)
		return "the same";
	return std::to_string(count) + " of " + std::to_string(a.size()) + " bytes, by " + std::to_string(most) + " at most, the first at " + std::to_string(first / 16u % kPictureW) +
		", " + std::to_string(first / 16u / kPictureW) + " channel " + std::to_string(first % 16u);
}

// The small set is another picture: with which of its steps? A set that has one of them, and the first set's kernels for the others
template <class F>
void WhichStep(const std::filesystem::path& folder, F&& start)
{
	const auto tiny = folder / L"unet_chain" / L"amd_ext_rdna3_small", usual = folder / L"unet_chain" / L"amd_ext_rdna3";
	const auto read = [](const std::filesystem::path& p) {
		std::ifstream in(p);
		std::vector<std::string> lines;
		for (std::string line; std::getline(in, line);)
			lines.push_back(line);
		return lines;
	};
	const auto ofSmall = read(tiny / L"unet_chain.tsv");
	auto ofUsual = read(usual / L"unet_chain.tsv");
	for (size_t i = 1u; i < ofUsual.size(); ++i)
		if (const size_t at = ofUsual[i].find("unet_"); at != std::string::npos)
		{
			const std::string file = ofUsual[i].substr(at, ofUsual[i].find('\t', at) - at);
			std::filesystem::copy_file(usual / file, tiny / ("usual_" + file), std::filesystem::copy_options::overwrite_existing);
			ofUsual[i].insert(at, "usual_");
		}
	for (size_t step = 0u; step < kUNetSteps; ++step)
	{
		std::ofstream out(tiny / L"unet_chain.tsv", std::ios::binary);
		for (size_t i = 0u; i < ofSmall.size(); ++i)
			out << (i == step + 1u ? ofSmall[i] : ofUsual[i]) << '\n';
		out.close();
		start(2);
		std::vector<uint8_t> shown;
		const bool made = Picture(&shown);
		std::printf("  step %zu alone in small tiles: %s\n", step, made ? Differs(shown, ordinary).c_str() : "no picture");
	}
}

// RDNA 3's two sets of ordinary kernels, in the tiles of RDNA 4 and in small ones, which take turns until the clock has said which stays. Both are emulated
void Tiles(const std::filesystem::path& folder)
{
	std::filesystem::copy_file(folder / L"unet_chain" / L"WaveMatrixSelfTest_rdna4.dxil", folder / L"unet_chain" / L"WaveMatrixSelfTest_rdna3.dxil",
		std::filesystem::copy_options::overwrite_existing);
	const auto ready = [] { return chainLogs.find("\"state\":\"small_tiles\",\"kernels\":\"ready\"") != std::string::npos; };
	const auto start = [&](int tiles) {
		chainLogs.clear();
		Install(folder, false, UNetArch::Rdna3, tiles);
		runtime.OnContextDestroyed(context);
		for (uint32_t i = 0u; i < 4u && !Picture(); ++i) {}
		for (uint32_t i = 0u; i < 6000u && tiles != 0 && !ready(); ++i)
			Sleep(20u);
		Check(ready() == (tiles != 0), "the small tiles' kernels: " + chainLogs);
	};
	std::vector<uint8_t> shown;
	start(0);
	Check(Picture(&ordinary), "the first set");
	const uint64_t usual = ordinaryGroups;
	Check(Picture(&shown) && shown == ordinary && ordinaryGroups == usual, "the first set, once more");
	// The first picture of the process against the same set's, made anew: what differs there isn't the tiles' doing
	for (int again = 0; again < 2; ++again)
	{
		start(0);
		const bool made = Picture(&shown);
		std::printf("  the first set, made anew: %s, %llu groups\n", made ? Differs(shown, ordinary).c_str() : "no picture", static_cast<unsigned long long>(ordinaryGroups));
		ordinary = shown;
	}

	start(2);
	const bool made = Picture(&shown);
	const uint64_t other = ordinaryGroups;
	if (!made || shown != ordinary)
	{
		std::printf("  small tiles: %s\n", made ? Differs(shown, ordinary).c_str() : "no picture");
		WhichStep(folder, start);
		Check(false, "small tiles make another picture");
	}
	Check(other != usual, "small tiles aren't what ran");
	std::printf("PASS small tiles make the same picture, in %llu groups instead of %llu\n", static_cast<unsigned long long>(other), static_cast<unsigned long long>(usual));
	// At a part of the size step 11 runs step 9's kernel, of the set that is on
	scale = 1;
	runtime.OnContextDestroyed(context);
	for (uint32_t i = 0u; i < 4u && !Picture(); ++i) {}
	std::vector<uint8_t> part;
	Check(Picture(&part), "small tiles at a part of the size");
	start(0);
	Check(Picture(&shown) && shown == part, "small tiles at a part of the size make another picture");
	std::printf("PASS the same at a part of the size\n");
	scale = 0;

	start(-1);
	uint32_t pictures = 0u, others = 0u;
	size_t at = std::string::npos;
	for (; pictures < 900u && at == std::string::npos; ++pictures)
	{
		Check(Picture(&shown) && shown == ordinary, "picture " + std::to_string(pictures) + " of the contest is another one");
		others += ordinaryGroups == other;
		Check(ordinaryGroups == other || ordinaryGroups == usual, "a picture of both sets");
		at = chainLogs.find("\"state\":\"small_tiles\",\"size\"");
	}
	Check(at != std::string::npos, "the clock didn't say anything: " + chainLogs);
	Check(others * 3u > pictures && others * 3u < pictures * 2u, "they don't take turns");
	const std::string said = chainLogs.substr(at, chainLogs.find('\n', at) - at);
	const bool won = said.find("\"runs\":\"small\"") != std::string::npos;
	for (uint32_t i = 0u; i < 5u; ++i)
		Check(Picture(&shown) && shown == ordinary && ordinaryGroups == (won ? other : usual), "what runs after " + said);
	std::printf("PASS the two took turns for %u pictures: %s\n", pictures, said.c_str());
}

} // namespace

int wmain(int argc, wchar_t** argv)
{
	Check(argc >= 4, "usage: aco_chain_test <folder with unet_chain> <aco_unet.bin> <stand_in.hlsl> [answers|sizes|times|ways|tiles]");
	const std::filesystem::path folder = argv[1];
	const std::wstring group = argc > 4 ? argv[4] : L"";
	std::ifstream in(argv[2], std::ios::binary);
	packFile.assign(std::istreambuf_iterator<char>(in), {});
	Check(pack.Open(packFile), "aco_unet.bin");
	std::filesystem::create_directories(folder / L"unet_chain" / L"aco");
	std::filesystem::copy_file(argv[2], folder / L"unet_chain" / L"aco" / L"aco_unet.bin", std::filesystem::copy_options::overwrite_existing);
	MakeEverything(folder, argv[3]);
	if (group == L"tiles")
	{
		Tiles(folder);
		std::printf("PASS all of it\n");
		std::fflush(stdout);
		std::_Exit(0);
	}
	Install(folder);
	if (group.empty() || group == L"answers") Answers(folder);
	if (group.empty() || group == L"sizes") Sizes(folder);
	if (group.empty() || group == L"times") Times();
	if (group == L"ways") Ways(folder);
	std::printf("PASS all of it\n");
	std::fflush(stdout);
	std::_Exit(0); // the compile worker's thread never ends
}
