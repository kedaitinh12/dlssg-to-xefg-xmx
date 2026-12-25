#pragma once
// --stable for the standalone tools. ID3D12Device::SetStablePowerState removes the device when Windows Developer
// Mode is off, after which every later call fails (seen as "CreateCommandQueue failed" on an RX 6700). So the call is
// only made with Developer Mode on, and a device that still got removed is recreated without stable clocks.

#include <Windows.h>
#include <d3d12.h>
#include "D3D12Dynamic.h"
#include <wrl/client.h>

#include <cstdio>

#pragma comment(lib, "advapi32.lib")

namespace xefg_tools
{
inline bool IsWindowsDeveloperModeOn() noexcept
{
	DWORD value = 0;
	DWORD size = sizeof(value);
	const LSTATUS st = RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\AppModelUnlock",
		L"AllowDevelopmentWithoutDevLicense", RRF_RT_REG_DWORD, nullptr, &value, &size);
	return st == ERROR_SUCCESS && value != 0;
}

// Returns false only when the device was removed and could not be recreated.
inline bool ApplyStablePowerState(Microsoft::WRL::ComPtr<ID3D12Device>& device, IUnknown* adapter,
	D3D_FEATURE_LEVEL featureLevel) noexcept
{
	if (!device)
		return false;
	if (!IsWindowsDeveloperModeOn())
	{
		std::printf("SetStablePowerState: skipped, Windows Developer Mode is off (clocks not locked, results still valid)\n");
		return true;
	}

	const HRESULT hr = device->SetStablePowerState(TRUE);
	const HRESULT removed = device->GetDeviceRemovedReason();
	if (SUCCEEDED(hr) && SUCCEEDED(removed))
	{
		std::printf("SetStablePowerState(TRUE): OK\n");
		return true;
	}

	std::printf("SetStablePowerState(TRUE): failed (hr=0x%08X, removed=0x%08X)\n", static_cast<unsigned>(hr),
		static_cast<unsigned>(removed));
	if (SUCCEEDED(removed))
		return true;

	device.Reset();
	if (FAILED(d3d12dyn::CreateDevice(adapter, featureLevel, IID_PPV_ARGS(&device))) || !device)
	{
		std::printf("ERROR: the device was removed by SetStablePowerState and could not be recreated; run again without --stable\n");
		return false;
	}
	std::printf("Device recreated without stable clocks\n");
	return true;
}
} // namespace xefg_tools
