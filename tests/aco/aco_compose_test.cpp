// SPDX-License-Identifier: GPL-3.0-or-later
//
// The U-Net's last step together with the composition (AcoCompose.h) on Windows' software renderer with Direct3D's debug layer: when the step is left out and when
// not, that it is recorded late wherever something else than the composition that was expected comes next, with its textures in the right states, and that no
// picture is ever shown that differs from the ordinary one. AMD's driver isn't here: compose_stand_in.hlsl is in the place of the machine code, which
// aco_unet_test.cpp runs, and of XeFG's network. This test takes the places of the U-Net's chain (MfgUNetChainRuntime.h), of the composition (OpticalD3d12.cpp) and
// of the list's hooks (wmma_route.cpp).
//
// usage: aco_compose_test <compose_stand_in.hlsl> [answers|times]

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <Windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "MfgPort/Aco/AcoCompose.h"
#include "MfgPort/OpticalD3d12Policy.h"
#include "../../tools/D3D12Dynamic.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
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

const xefg_aco::Chip kChip = xefg_aco::ChipOf(0x1002u, 0x7550u);
constexpr DXGI_FORMAT kPictureFormat = DXGI_FORMAT_R10G10B10A2_UNORM, kNetFormat = DXGI_FORMAT_R32G32B32A32_UINT;
constexpr UINT kOwnFrom = 100u; // descriptors that the comparison's images get

ComPtr<ID3D12Device> device;
ComPtr<ID3D12InfoQueue> messages;
ComPtr<ID3D12CommandQueue> queue;
ComPtr<ID3D12CommandAllocator> allocator;
ComPtr<ID3D12GraphicsCommandList> list;
ComPtr<ID3D12Fence> fence;
ComPtr<ID3D12DescriptorHeap> heap;
ComPtr<ID3D12RootSignature> stepRoot, compositionRoot, bothRoot;
ComPtr<ID3D12PipelineState> fill, step, composition, both;
ComPtr<ID3D12Resource> nothing;
HANDLE event = nullptr;
uint64_t fenceValue = 0u;
UINT increment = 0u;

// One size of the picture, with XeFG's textures
struct Size
{
	uint32_t w = 0u, h = 0u, netW = 0u, netH = 0u, padded = 0u, rows = 0u;
	UINT views = 0u; // skip, what step 11 makes (written, read), the picture, the older frame, the newer one, the reference's (written, read), its picture
	ComPtr<ID3D12Resource> in, skip, made, picture, older, newer, madeToo, pictureToo, back;
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT print{};
};
Size sizes[2];

D3D12_CPU_DESCRIPTOR_HANDLE Cpu(UINT i) { auto h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * increment; return h; }
D3D12_GPU_DESCRIPTOR_HANDLE Gpu(UINT i) { auto h = heap->GetGPUDescriptorHandleForHeapStart(); h.ptr += UINT64(i) * increment; return h; }

// ---- The driver, and what is told ------------------------------------------------------------------------------------------------------------------

bool mayBegin = true, takes = true;
uint32_t made = 0u, settled = 0u, wrong = 0u, slowOrdinary = 1u, slowBoth = 1u;
std::string lastLog, logs;
const uint8_t kElf[16]{ 1u };

HRESULT Make(ID3D12Device* d, const xefg_aco::Chip& chip, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** pipeline) noexcept
{
	Check(d == device.Get() && chip.machine == kChip.machine && elf.data() == kElf && threads == 128u, "what the driver is asked for");
	*pipeline = nullptr;
	if (!takes)
		return E_FAIL;
	++made;
	return both.CopyTo(pipeline);
}

// With the root signature (AcoUNetD3d12.h, Way): a driver that makes a pipeline of the empty shader, without the kernel
ComPtr<ID3D12PipelineState> shell;
uint32_t rooted = 0u;
bool ignores = false;
HRESULT MakeRooted(ID3D12Device* d, const xefg_aco::Chip& chip, ID3D12RootSignature* root, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** pipeline) noexcept
{
	Check(root != nullptr, "a kernel without its root signature");
	++rooted;
	if (!ignores)
		return Make(d, chip, elf, threads, pipeline);
	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = root;
	desc.CS = { xefg_aco::kShell, sizeof(xefg_aco::kShell) };
	Ok(d->CreateComputePipelineState(&desc, IID_PPV_ARGS(shell.ReleaseAndGetAddressOf())), "the empty shader");
	return shell.CopyTo(pipeline);
}
const xefg_aco::Way kBothWays{ &Make, &MakeRooted };
bool ways = false;

// The list's own functions, as wmma_route.cpp hands them over
ID3D12PipelineState* current = nullptr;
uint32_t stepRuns = 0u, bothRuns = 0u; // of the picture that is recorded

void STDMETHODCALLTYPE SetRoot(ID3D12GraphicsCommandList* l, ID3D12RootSignature* rs) { l->SetComputeRootSignature(rs); }
void STDMETHODCALLTYPE SetPipeline(ID3D12GraphicsCommandList* l, ID3D12PipelineState* pso)
{
	current = pso;
	if (pso == both.Get()) // it has the buffers beside MakeRoot's
		l->SetComputeRootSignature(bothRoot.Get());
	l->SetPipelineState(pso);
}
void STDMETHODCALLTYPE SetTable(ID3D12GraphicsCommandList* l, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h) { l->SetComputeRootDescriptorTable(i, h); }
void STDMETHODCALLTYPE SetConstants(ID3D12GraphicsCommandList* l, UINT i, UINT n, const void* data, UINT at)
{
	if (shell && current == shell.Get())
		return l->SetComputeRoot32BitConstants(i, n, data, at);
	Check(i == 0u && at == 0u && n <= 48u && (current == both.Get() || current == step.Get()), "the constants' place");
	uint32_t words[48]{};
	std::memcpy(words, data, n * 4u);
	const uint32_t from = current == both.Get() ? 0u : 16u; // LastPass has descriptors, ComposePass addresses
	const uint64_t in = words[from] | uint64_t(words[from + 1u] & 0xFFFFu) << 32u;
	words[47] = current == both.Get() ? wrong : 0u;
	l->SetComputeRoot32BitConstants(0u, 48u, words, 0u);
	l->SetComputeRootUnorderedAccessView(current == both.Get() ? 7u : 5u, in);
}
void STDMETHODCALLTYPE Barrier(ID3D12GraphicsCommandList* l, UINT n, const D3D12_RESOURCE_BARRIER* b) { l->ResourceBarrier(n, b); }
void STDMETHODCALLTYPE Dispatch(ID3D12GraphicsCommandList* l, UINT x, UINT y, UINT z)
{
	if (shell && current == shell.Get())
		return l->Dispatch(x, y, z);
	const bool one = current == both.Get();
	++(one ? bothRuns : stepRuns);
	Check(z == 1u, "groups");
	x *= 4u, y *= 2u; // the stand-ins have groups of 8 x 8, of the network's pixels or the picture's
	for (uint32_t i = 0u; i < (one ? slowBoth : slowOrdinary); ++i)
		l->Dispatch(x, y, z);
}
void STDMETHODCALLTYPE Copy(ID3D12GraphicsCommandList* l, const D3D12_TEXTURE_COPY_LOCATION* to, UINT x, UINT y, UINT z, const D3D12_TEXTURE_COPY_LOCATION* from, const D3D12_BOX* box)
{
	l->CopyTextureRegion(to, x, y, z, from, box);
}
const xefg_aco::ListCalls kCalls{ &SetRoot, &SetPipeline, &SetTable, &SetConstants, &Barrier, &Dispatch, &Copy };

// ---- The graphics card --------------------------------------------------------------------------------------------------------------------------------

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
	ComPtr<ID3D12Resource> r;
	Ok(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &d, type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST :
		type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(r.GetAddressOf())), "a buffer");
	return r;
}

ComPtr<ID3D12Resource> Texture(uint32_t w, uint32_t h, DXGI_FORMAT format, D3D12_RESOURCE_STATES state, const wchar_t* name)
{
	D3D12_HEAP_PROPERTIES properties{};
	properties.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC d{};
	d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	d.Width = w;
	d.Height = h;
	d.DepthOrArraySize = d.MipLevels = 1u;
	d.Format = format;
	d.SampleDesc.Count = 1u;
	d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	ComPtr<ID3D12Resource> r;
	Ok(device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(r.GetAddressOf())), "a texture");
	r->SetName(name);
	return r;
}

D3D12_RESOURCE_BARRIER Move(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
	return b;
}
void Moved(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
{
	const auto b = Move(r, from, to);
	list->ResourceBarrier(1u, &b);
}
constexpr auto kWritten = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, kCopied = D3D12_RESOURCE_STATE_COPY_SOURCE;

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
	for (UINT64 i = 0u, n = messages->GetNumStoredMessages(); i < n; ++i)
	{
		SIZE_T bytes = 0u;
		messages->GetMessage(i, nullptr, &bytes);
		std::vector<uint8_t> memory(bytes);
		auto* const m = reinterpret_cast<D3D12_MESSAGE*>(memory.data());
		if (SUCCEEDED(messages->GetMessage(i, m, &bytes)) && m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
			Fail(std::string("Direct3D's debug layer: ") + m->pDescription);
	}
	messages->ClearStoredMessages();
}

ComPtr<ID3D12RootSignature> Root(const std::vector<bool>& written, bool buffer)
{
	// 48 constants, then a table with one texture each, then the network's buffer
	std::vector<D3D12_DESCRIPTOR_RANGE> r(written.size());
	std::vector<D3D12_ROOT_PARAMETER> p(written.size() + 1u);
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants.Num32BitValues = 48u;
	UINT reads = 0u;
	for (size_t i = 0u; i < written.size(); ++i)
	{
		r[i] = { written[i] ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1u, written[i] ? 0u : reads++, 0u, 0u };
		p[i + 1u].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		p[i + 1u].DescriptorTable = { 1u, &r[i] };
	}
	if (buffer)
	{
		D3D12_ROOT_PARAMETER b{};
		b.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
		b.Descriptor.ShaderRegister = 8u;
		p.push_back(b);
	}
	const D3D12_ROOT_SIGNATURE_DESC d{ static_cast<UINT>(p.size()), p.data(), 0u, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
	ComPtr<ID3DBlob> blob, error;
	ComPtr<ID3D12RootSignature> rs;
	Ok(d3d12dyn::SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, blob.GetAddressOf(), error.GetAddressOf()), "a root signature");
	Ok(device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(rs.GetAddressOf())), "a root signature");
	return rs;
}

ComPtr<ID3D12PipelineState> Shader(const std::wstring& hlsl, const char* which, ID3D12RootSignature* rs)
{
	const D3D_SHADER_MACRO defines[]{ { which, "1" }, { nullptr, nullptr } };
	ComPtr<ID3DBlob> code, errors;
	if (const HRESULT hr = D3DCompileFromFile(hlsl.c_str(), defines, nullptr, "main", "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, code.GetAddressOf(), errors.GetAddressOf()); FAILED(hr))
		Fail("compose_stand_in.hlsl: " + (errors ? std::string(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize()) : std::to_string(hr)));
	D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
	d.pRootSignature = rs;
	d.CS = { code->GetBufferPointer(), code->GetBufferSize() };
	ComPtr<ID3D12PipelineState> pso;
	Ok(device->CreateComputePipelineState(&d, IID_PPV_ARGS(pso.GetAddressOf())), which);
	return pso;
}

uint32_t rng = 0x5EED1234u;
uint32_t Random() { return (rng = rng * 1664525u + 1013904223u) >> 8u; }

void Upload(ID3D12Resource* to, uint32_t mask, std::vector<ComPtr<ID3D12Resource>>& keep)
{
	const auto d = to->GetDesc();
	D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
	UINT64 bytes = 0u;
	device->GetCopyableFootprints(&d, 0u, 1u, 0u, &fp, nullptr, nullptr, &bytes);
	auto from = Buffer(bytes, D3D12_HEAP_TYPE_UPLOAD);
	uint32_t* at = nullptr;
	Ok(from->Map(0u, nullptr, reinterpret_cast<void**>(&at)), "Map");
	for (uint64_t i = 0u; i < bytes / 4u; ++i)
		at[i] = (Random() << 12u ^ Random()) & mask;
	from->Unmap(0u, nullptr);
	D3D12_TEXTURE_COPY_LOCATION src{ from.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }, dst{ to, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	src.PlacedFootprint = fp;
	Moved(to, kRead, D3D12_RESOURCE_STATE_COPY_DEST);
	list->CopyTextureRegion(&dst, 0u, 0u, 0u, &src, nullptr);
	Moved(to, D3D12_RESOURCE_STATE_COPY_DEST, kRead);
	keep.push_back(std::move(from));
}

void MakeEverything(const std::wstring& hlsl)
{
	const HMODULE d3d12 = d3d12dyn::Module();
	const auto getDebug = d3d12 ? reinterpret_cast<PFN_D3D12_GET_DEBUG_INTERFACE>(reinterpret_cast<void*>(GetProcAddress(d3d12, "D3D12GetDebugInterface"))) : nullptr;
	ComPtr<ID3D12Debug> debug;
	Check(getDebug != nullptr, "d3d12.dll");
	Ok(getDebug(IID_PPV_ARGS(debug.GetAddressOf())), "the debug layer, without which this test says too little");
	debug->EnableDebugLayer();
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter> warp;
	Ok(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf())), "DXGI");
	Ok(factory->EnumWarpAdapter(IID_PPV_ARGS(warp.GetAddressOf())), "WARP");
	Ok(d3d12dyn::CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(device.GetAddressOf())), "the device");
	Ok(device.As(&messages), "the debug layer's messages");
	messages->SetMessageCountLimit(~0ull);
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

	stepRoot = Root({ false, false, false, true }, true); // MakeRoot's, and the buffer
	compositionRoot = Root({ false, false, false, true }, false);
	bothRoot = Root({ false, true, false, false, false, false }, true);
	fill = Shader(hlsl, "FILL", stepRoot.Get());
	step = Shader(hlsl, "STEP", stepRoot.Get());
	composition = Shader(hlsl, "COMPOSITION", compositionRoot.Get());
	both = Shader(hlsl, "BOTH", bothRoot.Get());
	nothing = Buffer(65536u, D3D12_HEAP_TYPE_DEFAULT);

	Open();
	std::vector<ComPtr<ID3D12Resource>> keep;
	const std::pair<uint32_t, uint32_t> pictures[]{ { 401u, 151u }, { 320u, 96u } };
	for (uint32_t i = 0u; i < 2u; ++i)
	{
		Size& s = sizes[i];
		s.w = pictures[i].first, s.h = pictures[i].second;
		s.netW = (s.w + 1u) / 2u, s.netH = (s.h + 1u) / 2u;
		s.padded = ((s.netW + 1u) / 2u + 2u + 15u) & ~15u, s.rows = (s.netH + 1u) / 2u + 2u;
		s.in = Buffer(uint64_t(s.padded) * s.rows * 16u, D3D12_HEAP_TYPE_DEFAULT);
		s.skip = Texture(s.netW, s.netH, kNetFormat, kRead, L"skip");
		s.made = Texture(s.netW, s.netH, kNetFormat, kWritten, L"what step 11 makes");
		s.madeToo = Texture(s.netW, s.netH, kNetFormat, kWritten, L"the reference's");
		s.older = Texture(s.w, s.h, kPictureFormat, kRead, L"the older frame");
		s.newer = Texture(s.w, s.h, kPictureFormat, kRead, L"the newer frame");
		s.picture = Texture(s.w, s.h, kPictureFormat, kWritten, L"the picture");
		s.pictureToo = Texture(s.w, s.h, kPictureFormat, kWritten, L"the reference's picture");
		Upload(s.skip.Get(), 1023u, keep);
		Upload(s.older.Get(), ~0u, keep);
		Upload(s.newer.Get(), ~0u, keep);
		const auto d = s.picture->GetDesc();
		UINT64 bytes = 0u;
		device->GetCopyableFootprints(&d, 0u, 1u, 0u, &s.print, nullptr, nullptr, &bytes);
		s.back = Buffer((bytes + 511u) / 512u * 1024u, D3D12_HEAP_TYPE_READBACK);
		s.views = i * 16u;
		ID3D12Resource* const all[]{ s.skip.Get(), s.made.Get(), s.made.Get(), s.picture.Get(), s.older.Get(), s.newer.Get(), s.madeToo.Get(), s.madeToo.Get(), s.pictureToo.Get() };
		const bool writes[]{ false, true, false, true, false, false, true, false, true };
		for (UINT v = 0u; v < 9u; ++v)
			writes[v] ? device->CreateUnorderedAccessView(all[v], nullptr, nullptr, Cpu(s.views + v)) : device->CreateShaderResourceView(all[v], nullptr, Cpu(s.views + v));
	}
	Run();
}

// ---- A picture of XeFG's ------------------------------------------------------------------------------------------------------------------------------

auto& compose = xefg_aco::TheCompose();
uint32_t pictures = 0u;

void Install()
{
	xefg_aco::Compose::Hooks hooks;
	hooks.begin = []() noexcept { return mayBegin; };
	hooks.settled = []() noexcept { ++settled; };
	hooks.log = [](const char* stage, const std::string& fields) noexcept {
		std::printf("  %s {%s}\n", stage, fields.c_str());
		lastLog = fields, logs += fields + "\n";
	};
	compose.Install(hooks);
	mayBegin = takes = true;
	made = settled = wrong = 0u, slowOrdinary = slowBoth = 1u;
	logs.clear(), lastLog.clear();
}

void OrdinaryStep(const Size& s, UINT to)
{
	const uint32_t words[48]{ s.netW, s.netH, s.padded };
	list->SetComputeRootSignature(stepRoot.Get());
	list->SetPipelineState(step.Get());
	list->SetComputeRoot32BitConstants(0u, 48u, words, 0u);
	list->SetComputeRootDescriptorTable(1u, Gpu(s.views));
	list->SetComputeRootDescriptorTable(2u, Gpu(s.views));
	list->SetComputeRootDescriptorTable(3u, Gpu(s.views));
	list->SetComputeRootDescriptorTable(4u, Gpu(s.views + to));
	list->SetComputeRootUnorderedAccessView(5u, s.in->GetGPUVirtualAddress());
	list->Dispatch((s.netW + 7u) / 8u, (s.netH + 7u) / 8u, 1u);
}
void OrdinaryComposition(const Size& s, UINT from, D3D12_GPU_DESCRIPTOR_HANDLE to)
{
	list->SetComputeRootSignature(compositionRoot.Get());
	list->SetPipelineState(composition.Get());
	list->SetComputeRootDescriptorTable(1u, Gpu(s.views + from));
	list->SetComputeRootDescriptorTable(2u, Gpu(s.views + 4u));
	list->SetComputeRootDescriptorTable(3u, Gpu(s.views + 5u));
	list->SetComputeRootDescriptorTable(4u, to);
	for (uint32_t i = 0u; i < slowOrdinary; ++i)
		list->Dispatch((s.w + 7u) / 8u, (s.h + 7u) / 8u, 1u);
}

enum class After
{
	Composition,      // the one that was expected
	OtherComposition, // one that the kernel can't stand in for
	OtherPass,        // another shader
	OtherMemory,      // barriers that give the memory of XeFG's textures to others
	SkipWritten,      // the texture that step 11 adds is written again before the composition
	OtherHeap,        // other descriptors
	Nothing,          // the list ends
	SwitchedOff,      // the expected one, but the player has switched it off in between
};
constexpr const char* kNames[]{ "the composition", "another composition", "another pass", "memory for others", "the skip is written", "another heap", "the end of the list", "switched off meanwhile" };

struct Shown
{
	bool leftOut = false;       // step 11 was, at first
	uint32_t steps = 0u, both = 0u; // with the comparison's
};

bool Same(const Size& s)
{
	const uint8_t* at = nullptr;
	Ok(s.back->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&at))), "Map");
	bool same = true;
	const size_t second = s.back->GetDesc().Width / 2u;
	for (uint32_t y = 0u; y < s.h && same; ++y)
		same = std::memcmp(at + size_t(y) * s.print.Footprint.RowPitch, at + second + size_t(y) * s.print.Footprint.RowPitch, s.w * 4u) == 0;
	s.back->Unmap(0u, nullptr);
	return same;
}

Shown Picture(uint32_t size = 0u, After after = After::Composition, bool expected = true)
{
	const Size& s = sizes[size];
	Shown shown;
	stepRuns = bothRuns = 0u;
	Open();
	{
		// Other numbers for each picture, so that one from before is seen
		const uint32_t words[48]{ ++pictures };
		list->SetComputeRootSignature(stepRoot.Get());
		list->SetPipelineState(fill.Get());
		list->SetComputeRoot32BitConstants(0u, 48u, words, 0u);
		list->SetComputeRootUnorderedAccessView(5u, s.in->GetGPUVirtualAddress());
		list->Dispatch((s.padded * s.rows + 63u) / 64u, 1u, 1u);
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		list->ResourceBarrier(1u, &b);
	}
	const auto uav = [] {
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		list->ResourceBarrier(1u, &b);
	};

	// The chain's last step
	compose.Expect(list.Get(), expected);
	if (compose.Expected(list.Get()))
	{
		xefg_aco::Tail tail;
		tail.list = list.Get();
		tail.width = s.netW, tail.height = s.netH;
		tail.in = { { s.in->GetGPUVirtualAddress(), s.in->GetDesc().Width }, (s.netW + 1u) / 2u, (s.netH + 1u) / 2u, 16u, s.padded, s.rows };
		tail.weights = tail.params = { nothing->GetGPUVirtualAddress(), 65536u };
		tail.pass = xefg_aco::LastPass(kChip, 192u, s.netW, s.netH, tail.in, tail.weights, tail.params);
		Check(tail.pass.Valid(), "step 11's pass");
		tail.root = stepRoot.Get(), tail.pipeline = step.Get();
		tail.skip = Gpu(s.views), tail.made = Gpu(s.views + 1u);
		const xefg_aco::Pack::Object object{ std::span<const uint8_t>(kElf), 128u };
		shown.leftOut = ways ? compose.Offer(device.Get(), kChip, kBothWays, object, tail) : compose.Offer(device.Get(), kChip, &Make, object, tail);
	}
	Check(shown.leftOut == compose.LeftOut(list.Get()), "whether the step was left out");
	if (!shown.leftOut)
	{
		OrdinaryStep(s, 1u);
		uav();
	}

	// XeFG's barriers, and what comes after them
	if (after == After::OtherMemory)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
		Check(compose.OnBarriers(list.Get(), kCalls, 1u, &b) == shown.leftOut, "a barrier for other textures in the same memory");
		list->ResourceBarrier(1u, &b);
	}
	const bool skipWritten = after == After::SkipWritten;
	const D3D12_RESOURCE_BARRIER barriers[]{ Move(s.made.Get(), kWritten, kRead), Move(s.skip.Get(), kRead, kWritten) };
	Check(!compose.OnBarriers(list.Get(), kCalls, skipWritten ? 2u : 1u, barriers), "XeFG's usual barriers");
	list->ResourceBarrier(skipWritten ? 2u : 1u, barriers);
	if (after == After::SwitchedOff)
		compose.Want(Mode::Off);
	if (after == After::OtherPass)
		compose.Late(list.Get(), kCalls, "other_pass");
	if (after == After::OtherHeap || after == After::Nothing)
		Check(compose.End(list.Get(), kCalls, after == After::Nothing ? "no_composition" : "heap") == shown.leftOut, "the end of the list");

	xefg_aco::Composition c;
	c.device = device.Get();
	{
		uint32_t w[51]{}, x[18]{};
		const auto number = [&](uint32_t i, float v) { w[i] = std::bit_cast<uint32_t>(v); };
		w[8] = s.w, w[9] = s.h, number(10u, 1.0f / float(s.w)), number(11u, 1.0f / float(s.h)), w[12] = s.w / 2u, w[13] = s.h / 2u;
		w[36] = s.w / 8u, w[37] = s.h / 8u, w[38] = s.w, w[39] = s.h, w[46] = s.w / 8u, number(50u, 0.5f);
		x[12] = s.w, x[13] = s.h;
		OpticalD3d12Policy::PackD3d12ComposeMapCbv(x, w, c.numbers, true);
	}
	const uint64_t va = nothing->GetGPUVirtualAddress();
	c.memory = { va, va, va, va, va, va };
	c.picture = Gpu(s.views + 3u), c.older = Gpu(s.views + 4u), c.newer = Gpu(s.views + 5u), c.motion = c.noise = Gpu(s.views + 4u);
	c.format = static_cast<uint32_t>(kPictureFormat);
	c.skip = reinterpret_cast<uint64_t>(s.skip.Get());
	c.own = [](void*, uint32_t index, D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu) noexcept {
		Check(index < 2u * xefg_aco::Compose::kOwnSets, "a descriptor of its own");
		cpu = Cpu(kOwnFrom + index), gpu = Gpu(kOwnFrom + index);
		return true;
	};
	const xefg_aco::Composition* const fits = after == After::OtherComposition ? nullptr : &c;
	if (!compose.Record(list.Get(), kCalls, fits))
	{
		OrdinaryComposition(s, 2u, c.picture);
		compose.Try(list.Get(), kCalls, fits, [&](D3D12_GPU_DESCRIPTOR_HANDLE to) { OrdinaryComposition(s, 2u, to); });
	}
	Check(!compose.LeftOut(list.Get()), std::string("step 11 was never recorded: ") + kNames[static_cast<size_t>(after)]);
	Check(!compose.End(list.Get(), kCalls, "no_composition"), "the end of the list, after the composition");
	shown.steps = stepRuns, shown.both = bothRuns;

	// The same picture without any of it
	Moved(s.made.Get(), kRead, kWritten);
	if (skipWritten)
		Moved(s.skip.Get(), kWritten, kRead);
	OrdinaryStep(s, 6u);
	Moved(s.madeToo.Get(), kWritten, kRead);
	OrdinaryComposition(s, 7u, Gpu(s.views + 8u));
	Moved(s.madeToo.Get(), kRead, kWritten);
	ID3D12Resource* const shows[]{ s.picture.Get(), s.pictureToo.Get() };
	for (uint32_t i = 0u; i < 2u; ++i)
	{
		Moved(shows[i], kWritten, kCopied);
		D3D12_TEXTURE_COPY_LOCATION src{ shows[i], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, dst{ s.back.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		dst.PlacedFootprint = s.print;
		dst.PlacedFootprint.Offset = i * (s.back->GetDesc().Width / 2u);
		list->CopyTextureRegion(&dst, 0u, 0u, 0u, &src, nullptr);
		Moved(shows[i], kCopied, kWritten);
	}
	Run();
	Check(Same(s), std::string("another picture than the ordinary one: ") + kNames[static_cast<size_t>(after)] + ", picture " + std::to_string(pictures) + ", stage " +
		std::to_string(static_cast<int>(compose.Is().stage)) + ", " + lastLog);
	return shown;
}

uint32_t Until(Stage stage, uint32_t most, const std::string& what, uint32_t size = 0u)
{
	for (uint32_t i = 1u; i <= most; ++i)
	{
		Picture(size);
		if (compose.Is().stage == stage)
			return i;
	}
	Fail(what + ": not after " + std::to_string(most) + " pictures, but stage " + std::to_string(static_cast<int>(compose.Is().stage)) + ", " + lastLog);
}
// One dispatch for both, and no step 11
void Together(uint32_t count, const std::string& what, uint32_t size = 0u)
{
	for (uint32_t i = 0u; i < count; ++i)
	{
		const Shown p = Picture(size);
		Check(p.leftOut && p.steps == 0u && p.both == 1u, what + ": the kernel doesn't run by itself");
	}
}
// As ever, and nothing of the kernel's
void Apart(uint32_t count, const std::string& what)
{
	for (uint32_t i = 0u; i < count; ++i)
	{
		const Shown p = Picture();
		Check(!p.leftOut && p.steps == 0u && p.both == 0u, what + ": something else than the ordinary passes was recorded");
	}
}
void Refuses(Refusal why, uint32_t most, const std::string& what)
{
	const uint32_t after = Until(Stage::Refused, most, what);
	Check(compose.Is().refusal == why, what + ": refused as " + xefg_aco::NameOf(compose.Is().refusal));
	Apart(3u, what);
	std::printf("PASS %s: refused after %u pictures\n", what.c_str(), after);
}

void Answers()
{
	Install();
	Apart(5u, "off");
	Check(made == 0u && logs.empty() && compose.Is().stage == Stage::Off, "off, but something was done");
	std::printf("PASS off: the ordinary passes and nothing else\n");

	compose.Want(Mode::Keep);
	for (uint32_t i = 0u; i < 5u; ++i)
	{
		const Shown p = Picture(0u, After::Composition, false);
		Check(!p.leftOut && p.both == 0u && made == 0u, "a composition that wasn't expected");
	}
	mayBegin = false;
	Refuses(Refusal::Crashed, 1u, "a game that crashed on it before");
	Check(made == 0u && settled == 0u, "a pipeline was made after a crash");
	Install();
	takes = false;
	Refuses(Refusal::Driver, 1u, "a kernel that the driver doesn't take");
	Check(settled == 1u, "a refusal isn't a crash");
	takes = true;
	compose.Again();
	// One of the U-Net's kernels is in its first run, as at another size in the same list (AcoFirstRun.h): this one waits until the graphics card is through with it
	const uint32_t other = xefg_aco::TheFirstRun().Begin();
	Check(other != 0u, "another kernel's first run");
	for (uint32_t i = 0u; i < 20u; ++i)
		Check(Picture().both == 0u, "it runs for the first time beside another kernel that never ran");
	Check(made == 1u && compose.Is().stage == Stage::Comparing, "it doesn't wait for the other one");
	xefg_aco::TheFirstRun().Done(other);
	const uint32_t after = Until(Stage::On, 400u, "the same picture");
	const uint32_t next = xefg_aco::TheFirstRun().Begin();
	Check(next != 0u, "its own first run has no end");
	xefg_aco::TheFirstRun().Done(next);
	Check(made == 1u && logs.find("\"state\":\"alike\"") != std::string::npos, "it's used without a comparison: " + logs);
	Together(20u, "the same picture");
	std::printf("PASS the same picture: in use after %u pictures\n", after);

	compose.Want(Mode::Off);
	Apart(2u, "switched off");
	compose.Want(Mode::Keep);
	Together(2u, "switched on again");

	// Step 11 was left out, and something else comes
	for (const After other : { After::OtherComposition, After::OtherPass, After::OtherMemory, After::SkipWritten, After::OtherHeap, After::Nothing })
	{
		const std::string what = std::string("left out, then ") + kNames[static_cast<size_t>(other)];
		const Shown p = Picture(0u, other);
		Check(p.leftOut && p.steps == 1u && p.both == 0u, what + ": step 11 isn't recorded once, but " + std::to_string(p.steps) + " times");
		Check(lastLog.find("last_step_late") != std::string::npos, what + ": " + lastLog);
		Apart(xefg_aco::Compose::kStandsDown - 1u, what + ", and the pictures after it");
		Together(2u, what + ", and later");
		std::printf("PASS %s: recorded late, the picture is right\n", what.c_str());
	}
	{
		const Shown p = Picture(0u, After::SwitchedOff);
		Check(p.leftOut && p.steps == 0u && p.both == 1u, "switched off between the two");
		Apart(1u, "switched off between the two");
		compose.Want(Mode::Keep);
		Together(1u, "and on again");
	}
	{
		// The size changes
		const Shown p = Picture(1u);
		Check(p.leftOut && p.steps == 1u, "another size: step 11 isn't recorded late");
		Until(Stage::On, 600u, "another size", 1u);
		for (uint32_t i = 0u; i < xefg_aco::Compose::kStandsDown && !Picture(1u).leftOut; ++i) {} // it rests after a late step, too
		Together(3u, "another size", 1u);
		std::printf("PASS another size: recorded late, compared again, then in use\n");
	}
	// Every second one is late: XEFG_ACO_COMPOSE_TEST
	compose.TestLate(true);
	uint32_t late = 0u;
	for (uint32_t i = 0u; i < 40u; ++i)
	{
		const Shown p = Picture(1u);
		Check(p.leftOut && p.steps + p.both == 1u, "the test for late steps");
		late += p.steps;
	}
	compose.TestLate(false);
	Together(1u, "after the test for late steps", 1u);
	Check(late == 20u && compose.Is().stage == Stage::On, "the test for late steps: " + std::to_string(late));
	std::printf("PASS every second step late, and every picture is right\n");

	// It's never the right one
	uint32_t left = 0u;
	for (uint32_t i = 0u; i < 2000u && compose.Is().stage == Stage::On; ++i)
		left += Picture(1u, After::OtherComposition).leftOut;
	Check(left == xefg_aco::Compose::kMostLate && compose.Is().refusal == Refusal::Composition, "left out " + std::to_string(left) + " times for nothing");
	Apart(xefg_aco::Compose::kStandsDown + 5u, "after that");
	std::printf("PASS never the composition that was expected: given up after %u times\n", left);

	for (const uint32_t how : { 1u, 2u })
	{
		Install();
		wrong = how;
		Refuses(Refusal::Different, 60u, how == 1u ? "one pixel of 64 is another one" : "it writes nothing");
	}
}

void Times()
{
	compose.Want(Mode::Trial);
	Install();
	slowOrdinary = 6u;
	Until(Stage::Measuring, 400u, "the comparison before the race");
	Until(Stage::On, 1200u, "it's faster");
	Check(compose.Is().gain > 0.2f, "by how much: " + lastLog);
	Together(5u, "it's faster");
	std::printf("PASS it's faster: %s\n", lastLog.c_str());
	Install();
	slowBoth = 12u;
	const uint32_t after = Until(Stage::Slower, 1500u, "it's slower");
	Apart(5u, "it's slower");
	std::printf("PASS it's slower: %u pictures, %s\n", after, lastLog.c_str());
}

// With the root signature, and back to without it
void Ways()
{
	ways = true;
	compose.Want(Mode::Keep);
	Install();
	Until(Stage::On, 400u, "with the root signature");
	Together(3u, "with the root signature");
	Check(rooted == 1u && made == 1u && logs.find("\"with_root_signature\":true") != std::string::npos && logs.find("different") == std::string::npos, "with the root signature: " + logs);
	std::printf("PASS with the root signature\n");

	Install();
	ignores = true, rooted = 0u;
	const uint32_t after = Until(Stage::On, 600u, "a driver that makes a pipeline of the empty shader");
	Together(3u, "a driver that makes a pipeline of the empty shader");
	Check(rooted == 1u && made == 1u && logs.find("\"state\":\"different_with_root_signature\"") != std::string::npos && logs.find("\"with_root_signature\":false") != std::string::npos,
		"what the empty shader didn't write: " + logs);
	std::printf("PASS a driver that makes a pipeline of the empty shader: in use without the root signature after %u pictures\n", after);

	Install();
	wrong = 2u, rooted = 0u;
	Refuses(Refusal::Different, 120u, "wrong both ways");
	Check(rooted == 1u && made == 1u, "wrong both ways, more than once: " + logs);
}

} // namespace

int wmain(int argc, wchar_t** argv)
{
	Check(argc >= 2, "usage: aco_compose_test <compose_stand_in.hlsl> [answers|times|ways]");
	const std::wstring group = argc > 2 ? argv[2] : L"";
	MakeEverything(argv[1]);
	if (group.empty() || group == L"answers") Answers();
	if (group.empty() || group == L"times") Times();
	if (group.empty() || group == L"ways") Ways();
	std::printf("PASS all of it\n");
	std::fflush(stdout);
	std::_Exit(0);
}
