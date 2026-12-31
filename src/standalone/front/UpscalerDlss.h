#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What UpscalerDlss.cpp calls NVIDIA's NGX with, declared from scratch like src/NGX.h. By itself here for the test, which has its own.

#include "Upscaler.h"

#include "../../NGX.h"

namespace xemfg_standalone
{

struct NgxPaths
{
	const wchar_t* const* paths;
	uint32_t count;
};
struct NgxLogging
{
	void* callback;
	int32_t level;
	bool onlyCallback;
};
struct NgxFeatureInfo // NVSDK_NGX_FeatureCommonInfo
{
	NgxPaths dlls; // where nvngx_dlss.dll is
	void* internal;
	NgxLogging logging;
};
static_assert(sizeof(NgxFeatureInfo) == 40u);

// NVSDK_NGX_D3D12_*
struct NgxCalls
{
	NGXResult (*init)(const char* project, int32_t engine, const char* engineVersion, const wchar_t* data, ID3D12Device* device, uint32_t sdk,
		const NgxFeatureInfo* info) = nullptr;
	NGXResult (*shutdown)(ID3D12Device* device) = nullptr; // null: somebody else started it
	NGXResult (*parameters)(NGXParameter** made) = nullptr; // GetCapabilityParameters: with what the graphics card can do
	NGXResult (*destroy)(NGXParameter* parameters) = nullptr;
	NGXResult (*create)(ID3D12GraphicsCommandList* list, uint32_t feature, NGXParameter* parameters, void** handle) = nullptr;
	NGXResult (*evaluate)(ID3D12GraphicsCommandList* list, const void* handle, const NGXParameter* parameters, void* progress) = nullptr;
	NGXResult (*release)(void* handle) = nullptr;
};

// A DLSS that is packed for OptiScaler's folder "custom": a dll that takes the place of nvngx_dlss.dll itself and not of the driver's part. It is started
// another way, and the parameters are the caller's own
struct NgxPackage
{
	NGXResult (*init)(unsigned long long application, const wchar_t* data, ID3D12Device* device, uint32_t sdk, const NgxFeatureInfo* info) = nullptr; // Init_Ext
	NGXResult (*populate)(NGXParameter* parameters) = nullptr; // PopulateParameters_Impl. It needn't be there
	decltype(NgxCalls::shutdown) shutdown = nullptr;
	decltype(NgxCalls::create) create = nullptr;
	decltype(NgxCalls::evaluate) evaluate = nullptr;
	decltype(NgxCalls::release) release = nullptr;
};
// There is one in a process: it stays loaded
NgxCalls CallsOf(const NgxPackage& package) noexcept;
// Of the first one in folder\custom\<name>\dlss, by name, or empty: its dll, whose name ends with nvngx.dll
std::wstring FindDlssPackage(const std::wstring& folder);

std::unique_ptr<SrBackend> MakeDlss(ID3D12Device* device, const OptiUpscale& first, const NgxCalls& calls, const std::wstring& folder, uint32_t preset, std::string& why);

} // namespace xemfg_standalone
