#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// How AMD's Direct3D 12 driver takes a kernel that is already machine code, by the interface that amdxc64.dll gives a game's device. It is declared here by
// hand, as in d3d12_native_wmma.h, and none of AMD's headers is in this repository. Its slots and ids are the ones that the builds of Overclockers and Valarck
// use (GPL-3.0, see NOTICE.md). There are two ways:
//
//   CreateComputePipelineFromElf  The kernel alone. Direct3D doesn't know which root signature it goes with.
//   CreateComputePipelineState    The kernel beside an ordinary description with the root signature and an empty shader of as many threads (kShell), so that
//                                 Direct3D, its debug layer and the driver know the signature. What the driver runs still has to be the kernel.
//
// The second one is tried first, and the first one wherever it isn't taken (Way). The driver doesn't look into such a kernel either way. What it writes is compared
// before it is used (AcoUNetPolicy.h). A driver that made a pipeline of the empty shader instead is found by that, and then the first way has its turn.

#include "AcoUNetPolicy.h"

#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <atomic>
#include <cstddef>
#include <cstring>
#include <new>
#include <vector>

namespace xefg_aco
{

using Microsoft::WRL::ComPtr;

struct IAmdExtFactory : IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* outer, REFIID riid, void** made) = 0;
};

struct ElfInfo
{
	uint32_t type = 2u; // PipelineElf
	void* next = nullptr;
	const void* elf = nullptr;
	size_t bytes = 0u;
	uint32_t threads[3]{ 1u, 1u, 1u };
};
static_assert(sizeof(ElfInfo) == 48u && offsetof(ElfInfo, elf) == 16u && offsetof(ElfInfo, threads) == 32u);

struct IAmdExtDevice5 : IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const void*, const void*, REFIID, void**) = 0;
	virtual void STDMETHODCALLTYPE PushMarker(ID3D12GraphicsCommandList*, const char*) = 0;
	virtual void STDMETHODCALLTYPE PopMarker(ID3D12GraphicsCommandList*) = 0;
	virtual void STDMETHODCALLTYPE SetMarker(ID3D12GraphicsCommandList*, const char*) = 0;
	virtual HRESULT STDMETHODCALLTYPE CheckExtFeatureSupport(uint32_t type, void* data, size_t bytes) const = 0;
	virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const void*, const void*, REFIID, void**) = 0;
	virtual HRESULT STDMETHODCALLTYPE CreatePipelineState(const void*, const void*, REFIID, void**) = 0;
	virtual void STDMETHODCALLTYPE SetPrimitiveTopology(ID3D12GraphicsCommandList*, uint32_t) = 0;
	virtual HRESULT STDMETHODCALLTYPE CreateComputePipelineFromElf(const ElfInfo* info, REFIID riid, void** made) = 0;
};

inline constexpr GUID kIidAmdExtFactory{ 0x014937ECu, 0x9288u, 0x446Fu, { 0xA9u, 0xACu, 0xD7u, 0x5Au, 0x8Eu, 0x3Au, 0x98u, 0x4Fu } };
inline constexpr GUID kIidAmdExtDevice5{ 0xBDC14598u, 0xB7D2u, 0x4A8Du, { 0x9Cu, 0xA5u, 0x67u, 0x84u, 0x8Eu, 0x2Au, 0xF7u, 0x45u } };
inline constexpr uint32_t kFlagPalElf = 1u << 3u; // of what CheckExtFeatureSupport says for type 0: it takes ELF files for PAL

// [numthreads(128, 1, 1)] void main() {} by fxc, cs_5_0
inline constexpr uint32_t kShellThreads = 128u;
inline constexpr uint8_t kShell[]{
	0x44, 0x58, 0x42, 0x43, 0xa1, 0xde, 0x1d, 0xfe, 0x9d, 0x4c, 0xcf, 0x18, 0x4c, 0x50, 0x55, 0x5d, 0x85, 0xcc, 0xa4, 0x80, 0x01, 0x00, 0x00, 0x00, 0x74, 0x00, 0x00, 0x00, 0x03,
	0x00, 0x00, 0x00, 0x2c, 0x00, 0x00, 0x00, 0x3c, 0x00, 0x00, 0x00, 0x4c, 0x00, 0x00, 0x00, 0x49, 0x53, 0x47, 0x4e, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00,
	0x00, 0x00, 0x4f, 0x53, 0x47, 0x4e, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x53, 0x48, 0x45, 0x58, 0x20, 0x00, 0x00, 0x00, 0x50, 0x00, 0x05,
	0x00, 0x08, 0x00, 0x00, 0x00, 0x6a, 0x08, 0x00, 0x01, 0x9b, 0x00, 0x00, 0x04, 0x80, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x3e, 0x00, 0x00, 0x01,
};
static_assert(sizeof(kShell) == 116u);

// The machine that the driver took the last kernel as. For the log
inline std::atomic<uint8_t> gTakenAs{ 0u };

// root: null for the kernel alone
inline HRESULT Hand(ID3D12Device* device, const Chip& chip, ID3D12RootSignature* root, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** made) noexcept
{
	if (made == nullptr)
		return E_POINTER;
	*made = nullptr;
	const HMODULE amd = ::GetModuleHandleW(L"amdxc64.dll");
	const auto create = reinterpret_cast<HRESULT(WINAPI*)(IUnknown*, REFIID, void**)>(
		reinterpret_cast<void*>(amd ? ::GetProcAddress(amd, "AmdExtD3DCreateInterface") : nullptr));
	if (create == nullptr || device == nullptr || elf.size() <= Pack::kMachineAt)
		return E_NOINTERFACE;
	if (root != nullptr && threads != kShellThreads)
		return E_INVALIDARG;
	ComPtr<IAmdExtFactory> factory;
	ComPtr<IAmdExtDevice5> ext;
	if (FAILED(create(device, kIidAmdExtFactory, reinterpret_cast<void**>(factory.GetAddressOf()))) || !factory ||
		FAILED(factory->CreateInterface(device, kIidAmdExtDevice5, reinterpret_cast<void**>(ext.GetAddressOf()))) || !ext)
		return E_NOINTERFACE;
	uint32_t flags = 0u;
	if (FAILED(ext->CheckExtFeatureSupport(0u, &flags, sizeof(flags))) || (flags & kFlagPalElf) == 0u)
		return DXGI_ERROR_UNSUPPORTED;
	std::vector<uint8_t> object;
	try
	{
		object.assign(elf.begin(), elf.end());
	}
	catch (const std::bad_alloc&)
	{
		return E_OUTOFMEMORY;
	}
	ElfInfo info;
	info.elf = object.data();
	info.bytes = object.size();
	info.threads[0] = threads;
	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.pRootSignature = root;
	desc.CS = { kShell, sizeof(kShell) };
	const auto as = [&](uint8_t machine) noexcept {
		object[Pack::kMachineAt] = machine;
		const HRESULT hr = root ? ext->CreateComputePipelineState(&info, &desc, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(made)) :
								  ext->CreateComputePipelineFromElf(&info, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(made));
		if (SUCCEEDED(hr) && *made != nullptr)
			gTakenAs.store(machine, std::memory_order_relaxed);
		return hr;
	};
	HRESULT hr = as(chip.machine);
	for (const uint8_t machine : AlsoTakenAs(chip.machine))
		if (FAILED(hr) && machine != 0u)
			hr = as(machine);
	return SUCCEEDED(hr) && *made == nullptr ? E_FAIL : hr;
}
inline HRESULT MakeFromElf(ID3D12Device* device, const Chip& chip, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** made) noexcept
{
	return Hand(device, chip, nullptr, elf, threads, made);
}
inline HRESULT MakeWithRoot(ID3D12Device* device, const Chip& chip, ID3D12RootSignature* root, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** made) noexcept
{
	return root ? Hand(device, chip, root, elf, threads, made) : E_INVALIDARG;
}

// Which of the two ways the pipelines are made in. Tests have functions of their own in the driver's place
struct Way
{
	HRESULT (*make)(ID3D12Device*, const Chip&, std::span<const uint8_t>, uint32_t, ID3D12PipelineState**) noexcept = &MakeFromElf;
	HRESULT (*withRoot)(ID3D12Device*, const Chip&, ID3D12RootSignature*, std::span<const uint8_t>, uint32_t, ID3D12PipelineState**) noexcept = nullptr; // null: not that way
	HRESULT refused = S_OK; // what the driver said to withRoot, after which it isn't asked again

	HRESULT operator()(ID3D12Device* device, const Chip& chip, ID3D12RootSignature* root, std::span<const uint8_t> elf, uint32_t threads, ID3D12PipelineState** made) noexcept
	{
		if (withRoot != nullptr)
		{
			if (const HRESULT hr = withRoot(device, chip, root, elf, threads, made); SUCCEEDED(hr) && *made != nullptr)
				return hr;
			else
				refused = FAILED(hr) ? hr : E_FAIL;
			withRoot = nullptr;
			*made = nullptr;
		}
		return make(device, chip, elf, threads, made);
	}
};

// The one root signature of all the U-Net's kernels: parameter 0 has the 48 constants, 1 to 3 a table with one texture to read, 4 one with the one to write.
// The one of ComposePass has more tables. written: which of them, from 0 on, is the one to write
inline HRESULT MakeRoot(ID3D12Device* device, ComPtr<ID3D12RootSignature>& made, uint32_t tables = 4u, uint32_t written = 3u) noexcept
{
	const HMODULE d3d12 = ::GetModuleHandleW(L"d3d12.dll");
	const auto serialize = reinterpret_cast<PFN_D3D12_SERIALIZE_VERSIONED_ROOT_SIGNATURE>(
		reinterpret_cast<void*>(d3d12 ? ::GetProcAddress(d3d12, "D3D12SerializeVersionedRootSignature") : nullptr));
	constexpr uint32_t kMost = 8u;
	if (serialize == nullptr || device == nullptr || tables > kMost)
		return E_NOINTERFACE;
	D3D12_DESCRIPTOR_RANGE1 ranges[kMost]{};
	D3D12_ROOT_PARAMETER1 parameters[kMost + 1u]{};
	parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	parameters[0].Constants.Num32BitValues = 48u;
	for (UINT i = 0u; i < tables; ++i)
	{
		const bool write = i == written;
		ranges[i].RangeType = write ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
		ranges[i].NumDescriptors = 1u;
		ranges[i].BaseShaderRegister = write ? 0u : i - (i > written ? 1u : 0u);
		ranges[i].OffsetInDescriptorsFromTableStart = D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND;
		parameters[i + 1u].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		parameters[i + 1u].DescriptorTable.NumDescriptorRanges = 1u;
		parameters[i + 1u].DescriptorTable.pDescriptorRanges = &ranges[i];
	}
	D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
	desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
	desc.Desc_1_1.NumParameters = tables + 1u;
	desc.Desc_1_1.pParameters = parameters;
	ComPtr<ID3DBlob> blob;
	if (const HRESULT hr = serialize(&desc, blob.GetAddressOf(), nullptr); FAILED(hr))
		return hr;
	return device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(made.ReleaseAndGetAddressOf()));
}

} // namespace xefg_aco
