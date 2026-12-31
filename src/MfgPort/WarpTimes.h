#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The rewritten warp against XeFG's own by the graphics card's clock, on Direct3D 12. Nobody can tell their pictures apart (a pixel in 250 is another by 1
// of 1023 on WARP, and none is in model 16 with 10 bits), so only the time decides, and which takes less differs between cards. Where the rewritten one
// takes the place of XeFG's (cuda_route.cpp) its pipeline carries XeFG's, and in the first pictures the two take turns (KernelTrialPolicy.h): by the hooks
// of wmma_route.cpp, or by those of cuda_route.cpp on the CUDA path. Afterwards nothing is watched any more if the rewritten one stays.
//
// The rewritten warp once more with its weights declared to be constant (WarpConstantWeights, off by default, NVIDIA): the same program with a root
// signature that says of the tables' weights that nobody writes them any more (DATA_STATIC), which allows the driver to put them into the program. It
// takes turns with the one of the two that stayed. That NVIDIA's driver may gain by it, and how long to wait, is from Valarck's dlssg-to-xefg (src/
// TunedNative.inl and src/shaders/tuned/static_tables.py, GPL-3.0-or-later), which does it for a warp of its own and doesn't compare them.

#include <d3d12.h>

#include <array>
#include <cstdint>
#include <string>

namespace xefg_warp_times
{

// What the rewritten warp's pipeline was made in place of, both for the same root signature
void Add(ID3D12PipelineState* rewritten, ID3D12PipelineState* xefgs, uint32_t program) noexcept;

using CreateRootSignatureFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const void*, SIZE_T, REFIID, void**);
using CreatePipelineFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
// The one with constant weights, beside a pipeline that Add has had. desc: what rewritten was made of. The functions are the device's, without hooks
void AddConstant(ID3D12Device* device, ID3D12PipelineState* rewritten, const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc, uint32_t program,
	CreateRootSignatureFn createRootSignature, CreatePipelineFn createPipeline) noexcept;

// Whether Dispatch has something to do in the Execute that begins
bool Wants() noexcept;

// What XeFG has bound for the warp, to set it again: another root signature on the list, and everything that was bound is gone
struct Root
{
	static constexpr UINT kTables = 6u, kConstants = 6u; // the places of the tables, and of the only constants behind them
	static constexpr uint32_t kMost = 64u;

	ID3D12RootSignature* signature = nullptr;
	std::array<D3D12_GPU_DESCRIPTOR_HANDLE, kTables> tables{};
	std::array<uint32_t, kMost> words{};
	uint32_t tablesSet = 0u;
	uint64_t wordsSet = 0u;

	void Signature(ID3D12RootSignature* now) noexcept
	{
		signature = now;
		tablesSet = 0u;
		wordsSet = 0u;
	}
	void Table(UINT at, D3D12_GPU_DESCRIPTOR_HANDLE table) noexcept
	{
		if (at < kTables)
		{
			tables[at] = table;
			tablesSet |= 1u << at;
		}
	}
	void Constants(UINT at, UINT count, const void* values, UINT offset) noexcept
	{
		if (at != kConstants || !values || offset >= kMost || count > kMost - offset)
			return;
		for (UINT i = 0u; i < count; ++i)
		{
			words[offset + i] = static_cast<const uint32_t*>(values)[i];
			wordsSet |= uint64_t{ 1 } << (offset + i);
		}
	}
	// With another heap the tables of before mustn't be set again
	void Heap() noexcept { tablesSet = 0u; }
	bool Whole() const noexcept { return signature && tablesSet == (1u << kTables) - 1u && wordsSet != 0u; }
};

// The list's own functions, without the hooks that call Dispatch
struct Commands
{
	void (STDMETHODCALLTYPE* bind)(ID3D12GraphicsCommandList*, ID3D12PipelineState*) = nullptr;
	void (STDMETHODCALLTYPE* dispatch)(ID3D12GraphicsCommandList*, UINT, UINT, UINT) = nullptr;
	void (STDMETHODCALLTYPE* signature)(ID3D12GraphicsCommandList*, ID3D12RootSignature*) = nullptr;
	void (STDMETHODCALLTYPE* table)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) = nullptr;
	void (STDMETHODCALLTYPE* constants)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT) = nullptr;
};
// True: bound is one of those, and it, XeFG's or the one with constant weights has been dispatched. bound and root are bound again then. mayTime: nothing
// else is being measured. route: whose hooks they are, for the log
bool Dispatch(ID3D12GraphicsCommandList* list, const Commands& commands, ID3D12PipelineState* bound, const Root& root, UINT x, UINT y, UINT z, bool mayTime,
	const char* route) noexcept;

// The generator that used it goes, once the graphics card is through with it. What is known of the times stays
void Release() noexcept;

// For the menu, after "on": ", less time on this card" and the like. Empty before the first
std::string Says() noexcept;
// The same of the constant weights, whole: "on, less time on this card", "off: needs_nvidia"
std::string SaysConstant() noexcept;

// Whether the game's frames went through a warp that was rewritten, whichever of the two stayed
bool Seen() noexcept;

// XEFG_WARP_TIMES_TEST, for the workflow and only on Windows' software renderer: the rewritten warp runs there too. 1: its times count half, 2: double.
// With constant weights as well 3: a quarter, where the rewritten one's count half, 4: as they are, 5: half, where the rewritten one's count double.
// 4 and 5 begin with them after a quarter of the warps
int Test() noexcept;
bool IsTest(ID3D12Device* device) noexcept;

} // namespace xefg_warp_times
