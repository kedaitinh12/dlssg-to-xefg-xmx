#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The rewritten warp against XeFG's own by the graphics card's clock, on Direct3D 12. Nobody can tell their pictures apart (a pixel in 250 is another by 1
// of 1023 on WARP, and none is in model 16 with 10 bits), so only the time decides, and which takes less differs between cards. Where the rewritten one
// takes the place of XeFG's (cuda_route.cpp) its pipeline carries XeFG's, and in the first pictures the two take turns (KernelTrialPolicy.h): by the hooks
// of wmma_route.cpp, or by those of cuda_route.cpp on the CUDA path. Afterwards nothing is watched any more if the rewritten one stays.

#include <d3d12.h>

#include <cstdint>
#include <string>

namespace xefg_warp_times
{

// What the rewritten warp's pipeline was made in place of, both for the same root signature
void Add(ID3D12PipelineState* rewritten, ID3D12PipelineState* xefgs, uint32_t program) noexcept;

// Whether Dispatch has something to do in the Execute that begins
bool Wants() noexcept;

using BindFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
using DispatchFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
// True: bound is one of those, and it or XeFG's has been dispatched. bound is bound again then. mayTime: nothing else is being measured.
// route: whose hooks they are, for the log
bool Dispatch(ID3D12GraphicsCommandList* list, BindFn bind, DispatchFn dispatch, ID3D12PipelineState* bound, UINT x, UINT y, UINT z, bool mayTime,
	const char* route) noexcept;

// The generator that used it goes, once the graphics card is through with it. What is known of the times stays
void Release() noexcept;

// For the menu, after "on": ", less time on this card" and the like. Empty before the first
std::string Says() noexcept;

// Whether the game's frames went through a warp that was rewritten, whichever of the two stayed
bool Seen() noexcept;

// XEFG_WARP_TIMES_TEST, for the workflow and only on Windows' software renderer: the rewritten warp runs there too. 1: its times count half, 2: double
int Test() noexcept;
bool IsTest(ID3D12Device* device) noexcept;

} // namespace xefg_warp_times
