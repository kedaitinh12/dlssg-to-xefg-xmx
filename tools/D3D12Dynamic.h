#pragma once

// D3D12 exports resolved at run time instead of through d3d12.lib's import table: the Windows SDK's d3d12.lib
// imports one of these by ordinal (101), which CI's ordinal-import guard flags and which an older d3d12.dll
// (Windows 10) or a proxy may not resolve to the same function.

#include <windows.h>
#include <d3d12.h>

namespace d3d12dyn
{
inline HMODULE Module() noexcept
{
	static const HMODULE module = LoadLibraryW(L"d3d12.dll");
	return module;
}

inline HRESULT CreateDevice(IUnknown* adapter, D3D_FEATURE_LEVEL featureLevel, REFIID riid, void** device) noexcept
{
	static const auto fn = reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(
		Module() ? GetProcAddress(Module(), "D3D12CreateDevice") : nullptr);
	return fn ? fn(adapter, featureLevel, riid, device) : HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
}

inline HRESULT SerializeRootSignature(const D3D12_ROOT_SIGNATURE_DESC* desc, D3D_ROOT_SIGNATURE_VERSION version,
	ID3DBlob** blob, ID3DBlob** error) noexcept
{
	static const auto fn = reinterpret_cast<PFN_D3D12_SERIALIZE_ROOT_SIGNATURE>(
		Module() ? GetProcAddress(Module(), "D3D12SerializeRootSignature") : nullptr);
	return fn ? fn(desc, version, blob, error) : HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
}
} // namespace d3d12dyn
