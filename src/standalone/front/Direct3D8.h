#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The parts of Direct3D 8 that front/D3d8Front.cpp and its test use. Windows still has the dll, for 32-bit programs, but its SDK no longer has the
// header. Functions that nobody calls here only keep their place.

#include <Windows.h>
#include <unknwn.h>

namespace direct3d8
{

constexpr UINT kSdkVersion = 220u;
constexpr DWORD kHardware = 1u;                                                                                   // D3DDEVTYPE_HAL
constexpr DWORD kPure = 0x10u, kSoftwareVertices = 0x20u;                                                         // D3DCREATE_...
constexpr DWORD kR8G8B8 = 20u, kA8R8G8B8 = 21u, kX8R8G8B8 = 22u, kR5G6B5 = 23u, kX1R5G5B5 = 24u, kA1R5G5B5 = 25u; // D3DFMT_...
constexpr DWORD kSwapDiscard = 1u, kLockableBackBuffer = 1u, kReadOnly = 0x10u;                                   // D3DSWAPEFFECT_, D3DPRESENTFLAG_, D3DLOCK_
constexpr DWORD kZEnable = 7u, kSrcBlend = 19u, kDestBlend = 20u, kCullMode = 22u, kZFunc = 23u, kAlphaBlend = 27u, kLighting = 137u; // D3DRS_...

struct PresentParameters
{
	UINT width, height;
	DWORD format;
	UINT count;
	DWORD multiSample, swapEffect;
	HWND window;
	BOOL windowed, autoDepth;
	DWORD depthFormat, flags;
	UINT refreshRate, interval; // both for the full screen only
};
struct DisplayMode { UINT width, height, refreshRate; DWORD format; };
struct CreationParameters { UINT adapter; DWORD type; HWND focus; DWORD behavior; };
struct SurfaceDesc { DWORD format, type, usage, pool; UINT size; DWORD multiSample; UINT width, height; };
struct LockedRect { INT pitch; void* bits; };
struct Rect { LONG x1, y1, x2, y2; };

#define D3D8_PLACE(n) virtual void STDMETHODCALLTYPE Place##n() = 0;

struct Surface : IUnknown
{
	D3D8_PLACE(3) D3D8_PLACE(4) D3D8_PLACE(5) D3D8_PLACE(6) D3D8_PLACE(7)
	virtual HRESULT STDMETHODCALLTYPE GetDesc(SurfaceDesc* desc) = 0;
	virtual HRESULT STDMETHODCALLTYPE LockRect(LockedRect* locked, const RECT* part, DWORD flags) = 0;
	virtual HRESULT STDMETHODCALLTYPE UnlockRect() = 0;
};

struct SwapChain : IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE Present(const RECT* from, const RECT* to, HWND over, const RGNDATA* dirty) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetBackBuffer(UINT index, DWORD type, Surface** surface) = 0;
};

struct Direct3D;
struct Device : IUnknown
{
	D3D8_PLACE(3) D3D8_PLACE(4) D3D8_PLACE(5)
	virtual HRESULT STDMETHODCALLTYPE GetDirect3D(Direct3D** parent) = 0; // 6
	D3D8_PLACE(7)
	virtual HRESULT STDMETHODCALLTYPE GetDisplayMode(DisplayMode* mode) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetCreationParameters(CreationParameters* parameters) = 0;
	D3D8_PLACE(10) D3D8_PLACE(11) D3D8_PLACE(12)
	virtual HRESULT STDMETHODCALLTYPE CreateAdditionalSwapChain(PresentParameters* parameters, SwapChain** chain) = 0; // 13
	virtual HRESULT STDMETHODCALLTYPE Reset(PresentParameters* parameters) = 0;
	virtual HRESULT STDMETHODCALLTYPE Present(const RECT* from, const RECT* to, HWND over, const RGNDATA* dirty) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetBackBuffer(UINT index, DWORD type, Surface** surface) = 0;
	D3D8_PLACE(17) D3D8_PLACE(18) D3D8_PLACE(19) D3D8_PLACE(20) D3D8_PLACE(21) D3D8_PLACE(22) D3D8_PLACE(23) D3D8_PLACE(24)
	virtual HRESULT STDMETHODCALLTYPE CreateRenderTarget(UINT width, UINT height, DWORD format, DWORD multiSample, BOOL lockable, Surface** surface) = 0; // 25
	D3D8_PLACE(26)
	virtual HRESULT STDMETHODCALLTYPE CreateImageSurface(UINT width, UINT height, DWORD format, Surface** surface) = 0; // 27, in system memory
	virtual HRESULT STDMETHODCALLTYPE CopyRects(Surface* from, const RECT* parts, UINT count, Surface* to, const POINT* places) = 0;
	D3D8_PLACE(29) D3D8_PLACE(30)
	virtual HRESULT STDMETHODCALLTYPE SetRenderTarget(Surface* target, Surface* depth) = 0; // 31, null: the target stays
	virtual HRESULT STDMETHODCALLTYPE GetRenderTarget(Surface** target) = 0;
	D3D8_PLACE(33)
	virtual HRESULT STDMETHODCALLTYPE BeginScene() = 0; // 34
	virtual HRESULT STDMETHODCALLTYPE EndScene() = 0;
	virtual HRESULT STDMETHODCALLTYPE Clear(DWORD count, const Rect* rects, DWORD flags, DWORD color, float z, DWORD stencil) = 0;
	D3D8_PLACE(37) D3D8_PLACE(38) D3D8_PLACE(39) D3D8_PLACE(40) D3D8_PLACE(41) D3D8_PLACE(42) D3D8_PLACE(43) D3D8_PLACE(44) D3D8_PLACE(45) D3D8_PLACE(46)
	D3D8_PLACE(47) D3D8_PLACE(48) D3D8_PLACE(49)
	virtual HRESULT STDMETHODCALLTYPE SetRenderState(DWORD state, DWORD value) = 0; // 50
	virtual HRESULT STDMETHODCALLTYPE GetRenderState(DWORD state, DWORD* value) = 0;
	D3D8_PLACE(52) D3D8_PLACE(53) D3D8_PLACE(54) D3D8_PLACE(55) D3D8_PLACE(56) D3D8_PLACE(57) D3D8_PLACE(58) D3D8_PLACE(59) D3D8_PLACE(60) D3D8_PLACE(61)
	D3D8_PLACE(62) D3D8_PLACE(63) D3D8_PLACE(64) D3D8_PLACE(65) D3D8_PLACE(66) D3D8_PLACE(67) D3D8_PLACE(68) D3D8_PLACE(69)
	virtual HRESULT STDMETHODCALLTYPE DrawPrimitive(DWORD type, UINT first, UINT count) = 0; // 70
	virtual HRESULT STDMETHODCALLTYPE DrawIndexedPrimitive(DWORD type, UINT least, UINT vertices, UINT first, UINT count) = 0;
	virtual HRESULT STDMETHODCALLTYPE DrawPrimitiveUP(DWORD type, UINT count, const void* data, UINT stride) = 0;
	virtual HRESULT STDMETHODCALLTYPE DrawIndexedPrimitiveUP(DWORD type, UINT least, UINT vertices, UINT count, const void* indices, DWORD format, const void* data, UINT stride) = 0;
	D3D8_PLACE(74) D3D8_PLACE(75)
	virtual HRESULT STDMETHODCALLTYPE SetVertexShader(DWORD shader) = 0; // 76, or a vertex format
};

struct Direct3D : IUnknown
{
	D3D8_PLACE(3) D3D8_PLACE(4) D3D8_PLACE(5) D3D8_PLACE(6) D3D8_PLACE(7)
	virtual HRESULT STDMETHODCALLTYPE GetAdapterDisplayMode(UINT adapter, DisplayMode* mode) = 0; // 8
	virtual HRESULT STDMETHODCALLTYPE CheckDeviceType(UINT adapter, DWORD type, DWORD display, DWORD backBuffer, BOOL windowed) = 0;
	D3D8_PLACE(10) D3D8_PLACE(11) D3D8_PLACE(12) D3D8_PLACE(13) D3D8_PLACE(14)
	virtual HRESULT STDMETHODCALLTYPE CreateDevice(UINT adapter, DWORD type, HWND focus, DWORD behavior, PresentParameters* parameters, Device** device) = 0; // 15
};

#undef D3D8_PLACE

using CreateFn = Direct3D*(WINAPI*)(UINT version); // Direct3DCreate8

} // namespace direct3d8
