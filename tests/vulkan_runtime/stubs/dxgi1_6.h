// Minimal DXGI 1.6 stub for Linux syntax checks (RealVendor.cpp, xvk.h).
#pragma once
#include "dxgi1_4.h"

enum DXGI_GPU_PREFERENCE
{
	DXGI_GPU_PREFERENCE_UNSPECIFIED = 0,
};

struct DXGI_ADAPTER_DESC3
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

struct IDXGIAdapter4 : IDXGIAdapter3
{
	virtual HRESULT GetDesc3(DXGI_ADAPTER_DESC3*) { return E_FAIL; }
};

struct IDXGIFactory6 : IDXGIFactory4
{
	virtual HRESULT EnumAdapterByGpuPreference(UINT, DXGI_GPU_PREFERENCE, REFIID, void**) { return E_FAIL; }
};
