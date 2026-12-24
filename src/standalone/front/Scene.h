#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The depth, the motion vectors and the camera that the game draws its picture with, for the generator. MFG-Unlocker's scene feed finds them
// (third_party/scene_feed, dashdogy, MIT): among what the game draws, or in the call that it makes to its own upscaler. It hands them to an
// OptiScaler that asks for them, and this is that OptiScaler for it. 64-bit Direct3D 11 and 12 games.
//
// Off unless XeMFG-Standalone.ini has SceneData=1: it hooks the game's drawing from the start.

#include "../Protocol.h"

#include <Windows.h>
#include <dxgi.h>

struct ID3D11Device;
struct ID3D12Device;
struct ID3D12CommandQueue;

namespace xemfg_standalone
{

// The game's Present that a picture is taken at. Direct3D 11's device, or Direct3D 12's and the queue
struct ScenePlace
{
	IDXGISwapChain* chain;
	HWND window;
	uint32_t width, height, format;
	ID3D11Device* device11;
	ID3D12Device* device12;
	ID3D12CommandQueue* queue12;
};

#ifdef XEMFG_SCENE_FEED
void StartScene() noexcept; // before the game makes its device
void WatchScene(ID3D11Device* any) noexcept; // and before it makes its shaders. Any device shows where Direct3D 11's functions are
// In each of the game's Presents while the host takes pictures. number: the picture that is put into the slot after this. 0: none is
void FollowScene(const ScenePlace& place, Block& block, uint32_t slot, uint64_t number) noexcept;
void SceneMissed() noexcept;                                    // the picture didn't get into its slot after all
void SceneShown(IDXGISwapChain* chain, HRESULT shown) noexcept; // behind the Present
void SceneResize(IDXGISwapChain* chain) noexcept;               // before the buffers get another size
void LeaveScene() noexcept;                                     // the host takes no pictures
#else
inline void StartScene() noexcept {}
inline void WatchScene(ID3D11Device*) noexcept {}
inline void FollowScene(const ScenePlace&, Block&, uint32_t, uint64_t) noexcept {}
inline void SceneMissed() noexcept {}
inline void SceneShown(IDXGISwapChain*, HRESULT) noexcept {}
inline void SceneResize(IDXGISwapChain*) noexcept {}
inline void LeaveScene() noexcept {}
#endif

} // namespace xemfg_standalone
