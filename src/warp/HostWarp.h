#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Frame Warp behind OptiScaler's XeFG output (FGOutput = XeFG): XeFG's own swap chain shows the frames there, and each of them is turned to where the
// mouse points right before that. src/host/XeFgHost.cpp hands over what XeFG gets for the pictures and which swap chain it made,
// src/pacing/HostPresentWait.cpp says when a frame is about to be shown. What it goes by is in WarpPolicy.h and HostWarpPolicy.h.

#include "HostWarpPolicy.h"

#include <cstdint>

struct ID3D12CommandQueue;
struct ID3D12GraphicsCommandList;
struct IDXGISwapChain;
struct xefgd_exec_params_t;

namespace xemfg_warp::host
{

// The option is on
bool Wanted() noexcept;

// XeFG has made its swap chain, `context` is its handle. Both are XeFG's: no reference to the swap chain is kept, there can be only one for a window
// depthReversed: it was told that the depth is 1 where the picture begins
void Attach(const void* context, IDXGISwapChain* swapChain, ID3D12CommandQueue* queue, bool depthReversed) noexcept;
// After XeFG has destroyed it: nothing is shown any more
void Detach(const void* context) noexcept;

// Into the list that XeFG is about to make the first frame between two pictures with. True if the list has another descriptor heap now
bool Take(ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params) noexcept;
// XeFG is handed the depth or the motion of the picture `frame`, for the log: NextCamera in HostWarpPolicy.h
void Told(uint32_t frame) noexcept;
// XeFG's frames are turned off or on
void Pause() noexcept;

// Whether BeforePresent() has anything to do
bool Active() noexcept;
// XeFG's swap chain shows a frame next, which is in its back buffer and on its way on the swap chain's queue
void BeforePresent(From from, uint64_t place) noexcept;

const char* State() noexcept; // for the menu
// Where the game's picture begins, in the game's unit, for the limit of what stays still because it is near. 0: the game doesn't say. Below 0: no picture yet
double Begins() noexcept;
// Up to where something that stands still is the nearest of all, a weapon, in the same unit (Weapon in WarpPolicy.h). 0: nothing is known of one
double WeaponEnds() noexcept;
// How far away in that unit what the camera goes around is (Orbit in WarpPolicy.h). 0: it only turns, or nothing is known yet
double OrbitAhead() noexcept;
// How long a frame waits in the queue before the graphics card turns it, in ms (QueueWait.h): usually, or at least one time in ten. Below 0: not known
double QueueWaitMs(bool oneInTen) noexcept;
// By how much its turn is newer than when it was told to, with HostWarpLate (LateTurn.h), likewise
double LateMs(bool oneInTen) noexcept;

} // namespace xemfg_warp::host
