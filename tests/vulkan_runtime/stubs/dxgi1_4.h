// Minimal DXGI 1.4 stub for Linux syntax/regression checks (FrameGenerator.h, Log.cpp, VulkanRuntime.cpp).
#pragma once
#include "d3d12.h"

#define DXGI_ERROR_INVALID_CALL ((HRESULT)0x887A0001L)
#define DXGI_ERROR_NOT_FOUND ((HRESULT)0x887A0002L)
#define DXGI_ERROR_UNSUPPORTED ((HRESULT)0x887A0004L)
#define DXGI_ERROR_DEVICE_REMOVED ((HRESULT)0x887A0005L)
#define DXGI_ERROR_DEVICE_HUNG ((HRESULT)0x887A0006L)
#define DXGI_ERROR_DEVICE_RESET ((HRESULT)0x887A0007L)
#define DXGI_ERROR_WAS_STILL_DRAWING ((HRESULT)0x887A000AL)
#define DXGI_ERROR_DRIVER_INTERNAL_ERROR ((HRESULT)0x887A0020L)

enum DXGI_MEMORY_SEGMENT_GROUP
{
	DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0,
	DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL = 1,
};

struct DXGI_QUERY_VIDEO_MEMORY_INFO
{
	UINT64 Budget;
	UINT64 CurrentUsage;
	UINT64 AvailableForReservation;
	UINT64 CurrentReservation;
};

struct DXGI_ADAPTER_DESC
{
	WCHAR Description[128];
	UINT VendorId;
	UINT DeviceId;
	UINT SubSysId;
	UINT Revision;
	SIZE_T DedicatedVideoMemory;
	SIZE_T DedicatedSystemMemory;
	SIZE_T SharedSystemMemory;
	LUID AdapterLuid;
};

struct DXGI_ADAPTER_DESC1
{
	WCHAR Description[128];
	UINT VendorId;
	UINT DeviceId;
	UINT SubSysId;
	UINT Revision;
	SIZE_T DedicatedVideoMemory;
	SIZE_T DedicatedSystemMemory;
	SIZE_T SharedSystemMemory;
	LUID AdapterLuid;
	UINT Flags;
};

struct DXGI_ADAPTER_DESC2
{
	WCHAR Description[128];
	UINT VendorId;
	UINT DeviceId;
	UINT SubSysId;
	UINT Revision;
	SIZE_T DedicatedVideoMemory;
	SIZE_T DedicatedSystemMemory;
	SIZE_T SharedSystemMemory;
	LUID AdapterLuid;
	UINT Flags;
	UINT GraphicsPreemptionGranularity;
	UINT ComputePreemptionGranularity;
};

struct IDXGIDevice : IUnknown {};

struct IDXGIAdapter : IUnknown
{
	virtual HRESULT GetDesc(DXGI_ADAPTER_DESC*) { return E_FAIL; }
	virtual HRESULT CheckInterfaceSupport(REFGUID, LARGE_INTEGER*) { return E_FAIL; }
};

struct IDXGIAdapter1 : IDXGIAdapter
{
	virtual HRESULT GetDesc1(DXGI_ADAPTER_DESC1*) { return E_FAIL; }
};

struct IDXGIAdapter2 : IDXGIAdapter1
{
	virtual HRESULT GetDesc2(DXGI_ADAPTER_DESC2*) { return E_FAIL; }
};

struct IDXGIAdapter3 : IDXGIAdapter2
{
	virtual HRESULT QueryVideoMemoryInfo(UINT, DXGI_MEMORY_SEGMENT_GROUP, DXGI_QUERY_VIDEO_MEMORY_INFO*) { return E_FAIL; }
};

struct DXGI_SWAP_CHAIN_DESC;
struct IDXGISwapChain;

struct IDXGIFactory : IUnknown
{
	virtual HRESULT EnumAdapters(UINT, IDXGIAdapter**) { return E_FAIL; }
	virtual HRESULT CreateSwapChain(IUnknown*, DXGI_SWAP_CHAIN_DESC*, IDXGISwapChain**) { return E_FAIL; }
};

struct IDXGIFactory1 : IDXGIFactory
{
	virtual HRESULT EnumAdapters1(UINT, IDXGIAdapter1**) { return E_FAIL; }
};

struct DXGI_MODE_DESC
{
	UINT Width;
	UINT Height;
	UINT RefreshRateNumerator;
	UINT RefreshRateDenominator;
	DXGI_FORMAT Format;
	UINT ScanlineOrdering;
	UINT Scaling;
};

struct DXGI_SWAP_CHAIN_DESC
{
	DXGI_MODE_DESC BufferDesc;
	UINT SampleCount;
	UINT SampleQuality;
	UINT BufferUsage;
	UINT BufferCount;
	HWND OutputWindow;
	BOOL Windowed;
	UINT SwapEffect;
	UINT Flags;
};

struct IDXGIOutput : IUnknown {};

struct IDXGISwapChain : IUnknown
{
	virtual HRESULT GetDesc(DXGI_SWAP_CHAIN_DESC*) { return E_FAIL; }
};

struct IDXGISwapChain1 : IDXGISwapChain {};
struct IDXGISwapChain2 : IDXGISwapChain1 {};
struct IDXGISwapChain3 : IDXGISwapChain2
{
	virtual UINT GetCurrentBackBufferIndex() { return 0; }
};

struct DXGI_SWAP_CHAIN_DESC1
{
	UINT Width;
	UINT Height;
	DXGI_FORMAT Format;
	BOOL Stereo;
	UINT SampleCount;
	UINT SampleQuality;
	UINT BufferUsage;
	UINT BufferCount;
	UINT Scaling;
	UINT SwapEffect;
	UINT AlphaMode;
	UINT Flags;
};

struct DXGI_SWAP_CHAIN_FULLSCREEN_DESC
{
	UINT RefreshRateNumerator;
	UINT RefreshRateDenominator;
	UINT ScanlineOrdering;
	UINT Scaling;
	BOOL Windowed;
};

struct IDXGIFactory2 : IDXGIFactory1
{
	virtual BOOL IsWindowedStereoEnabled() { return FALSE; }
	virtual HRESULT CreateSwapChainForHwnd(IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**) { return E_FAIL; }
};

struct IDXGIFactory4 : IDXGIFactory2
{
	virtual HRESULT EnumAdapterByLuid(LUID, REFIID, void**) { return E_FAIL; }
};

inline HRESULT CreateDXGIFactory(REFIID, void**) { return E_FAIL; }
inline HRESULT CreateDXGIFactory1(REFIID, void**) { return E_FAIL; }
