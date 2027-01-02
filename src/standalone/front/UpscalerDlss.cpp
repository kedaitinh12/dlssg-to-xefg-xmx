// SPDX-License-Identifier: GPL-3.0-or-later
//
// Super resolution with NVIDIA's DLSS: nvngx_dlss.dll from the folder XeMFG-SR, run by the driver's NGX on NVIDIA's graphics cards, or by a
// replacement of it from that folder: one that runs DLSS on others (d4r's nvngx.dll on Radeon), or one with kernels of its own for NVIDIA's networks
// (Odd DLSS's on an RTX 50 or 40), or a package that is made for OptiScaler. NVIDIA's SDK isn't needed to build this.

#include "UpscalerDlss.h"
#include "Card.h"
#include "UpscalerOpenSr.h"

#include "../NgxParameters.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <type_traits>
#include <vector>

namespace xemfg_standalone
{
namespace
{
constexpr uint32_t kSuperSampling = 1u, kSdk = 0x15u;
constexpr char kProject[] = "5f1f0f0c-5d3c-4c67-9f0b-0f1a3f2d7c61"; // this program, for games without an id of their own
enum CreateFlag : int32_t
{
	Hdr = 1 << 0, MotionAtRenderSize = 1 << 1, JitteredMotion = 1 << 2, InvertedDepth = 1 << 3, AutoExposure = 1 << 6,
};
enum Quality : int32_t
{
	Performance = 0, Balanced = 1, MaxQuality = 2, UltraPerformance = 3, AntiAliasing = 5,
};

// NGX is started once for a device, however many upscalers there are while one takes over from another
class Ngx
{
public:
	static std::shared_ptr<Ngx> Start(ID3D12Device* device, const NgxCalls& calls, const std::wstring& folder, NGXResult& result)
	{
		static std::weak_ptr<Ngx> running;
		auto ngx = running.lock();
		if (ngx && ngx->device == device && ngx->calls.init == calls.init)
			return ngx;
		ngx = std::make_shared<Ngx>();
		const wchar_t* const path = folder.c_str();
		NgxFeatureInfo info{};
		info.dlls = { &path, 1u };
		result = calls.init(kProject, 0, "1.0", path, device, kSdk, &info);
		if (result != NGX_SUCCESS)
			return nullptr;
		ngx->calls = calls;
		ngx->device = device;
		running = ngx;
		return ngx;
	}
	~Ngx()
	{
		if (device && calls.shutdown)
			calls.shutdown(device);
	}

	NgxCalls calls;

private:
	ID3D12Device* device = nullptr;
};

class Dlss final : public SrBackend
{
public:
	~Dlss() override
	{
		if (feature)
			ngx->calls.release(feature);
		if (parameters)
			ngx->calls.destroy(parameters);
	}
	const char* Name() const noexcept override { return "DLSS"; }
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		const bool same = u.renderWidth == width && u.renderHeight == height;
		const bool within = u.renderWidth >= least[0] && u.renderHeight >= least[1] && u.renderWidth <= most[0] && u.renderHeight <= most[1];
		return u.output.width == outWidth && u.output.height == outHeight && (same || within) && Flags(u) == flags;
	}

	bool Open(ID3D12Device* device, const OptiUpscale& first, const NgxCalls& calls, const std::wstring& folder, uint32_t preset, std::string& why)
	{
		NGXResult r = NGX_SUCCESS;
		ngx = Ngx::Start(device, calls, folder, r);
		if (!ngx)
			return Failed("NGX's start", r, why);
		r = calls.parameters(&parameters);
		if (r != NGX_SUCCESS || !parameters)
			return Failed("NGX's parameters", r, why);
		if (parameters->GetOr("SuperSampling.Available", 0) == 0)
		{
			why = parameters->GetOr("SuperSampling.NeedsUpdatedDriver", 0) != 0 ? "the driver is too old for this nvngx_dlss.dll" :
				"it doesn't run on this graphics card, or nvngx_dlss.dll isn't in the folder XeMFG-SR";
			return false;
		}
		width = first.renderWidth;
		height = first.renderHeight;
		outWidth = first.output.width;
		outHeight = first.output.height;
		flags = Flags(first);
		// By what is drawn, which a game may have picked by itself: 1.5, 1.72, 2 and 3 are the usual ones
		const double ratio = static_cast<double>(outHeight) / height;
		parameters->Set("PerfQualityValue", static_cast<int>(ratio < 1.01 ? AntiAliasing : ratio < 1.61 ? MaxQuality : ratio < 1.86 ? Balanced : ratio < 2.5 ? Performance : UltraPerformance));
		Sizes();
		parameters->Set("CreationNodeMask", 1u);
		parameters->Set("VisibilityNodeMask", 1u);
		parameters->Set("Width", width);
		parameters->Set("Height", height);
		parameters->Set("OutWidth", outWidth);
		parameters->Set("OutHeight", outHeight);
		parameters->Set("DLSS.Feature.Create.Flags", static_cast<int>(flags));
		for (const char* const name : { "DLSS.Hint.Render.Preset.DLAA", "DLSS.Hint.Render.Preset.Quality", "DLSS.Hint.Render.Preset.Balanced", "DLSS.Hint.Render.Preset.Performance",
				 "DLSS.Hint.Render.Preset.UltraPerformance" })
			parameters->Set(name, preset);
		r = calls.create(static_cast<ID3D12GraphicsCommandList*>(first.commandList), kSuperSampling, parameters, &feature);
		return (r == NGX_SUCCESS && feature) || Failed("making DLSS", r, why);
	}

	uint32_t Record(const OptiUpscale& u, std::string& why) override
	{
		constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
		auto* const list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
		Borrowed borrowed;
		parameters->Set("Color", borrowed.Take(u.color, kRead));
		parameters->Set("Depth", borrowed.Take(u.depth, kRead));
		parameters->Set("MotionVectors", borrowed.Take(u.motion, kRead));
		parameters->Set("ExposureTexture", (flags & (Hdr | AutoExposure)) == Hdr ? borrowed.Take(u.exposure, kRead) : static_cast<ID3D12Resource*>(nullptr));
		parameters->Set("Output", borrowed.Take(u.output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
		parameters->Set("Jitter.Offset.X", u.jitterX);
		parameters->Set("Jitter.Offset.Y", u.jitterY);
		parameters->Set("MV.Scale.X", u.motionScaleX);
		parameters->Set("MV.Scale.Y", u.motionScaleY);
		parameters->Set("Sharpness", 0.0f);
		parameters->Set("Reset", (u.flags & OptiUpscale_Reset) != 0u ? 1 : 0);
		parameters->Set("DLSS.Render.Subrect.Dimensions.Width", u.renderWidth);
		parameters->Set("DLSS.Render.Subrect.Dimensions.Height", u.renderHeight);
		parameters->Set("DLSS.Pre.Exposure", u.preExposure > 0.0f ? u.preExposure : 1.0f);
		parameters->Set("DLSS.Exposure.Scale", 1.0f);
		parameters->Set("FrameTimeDeltaInMsec", u.frameTimeMs > 0.0f ? u.frameTimeMs : 16.7f);
		borrowed.Begin(list);
		const NGXResult r = ngx->calls.evaluate(list, feature, parameters, nullptr);
		borrowed.End(list);
		return r == NGX_SUCCESS ? OptiUpscaleResult_Evaluated : (Failed("DLSS", r, why), OptiUpscaleResult_Failed);
	}

private:
	// A game may change how much it draws from one picture to the next. Within these sizes it stays the same one
	void Sizes()
	{
		least[0] = most[0] = width;
		least[1] = most[1] = height;
		void* ask = nullptr;
		if (parameters->Get("DLSSOptimalSettingsCallback", &ask) != NGX_SUCCESS || !ask)
			return;
		parameters->Set("Width", outWidth);
		parameters->Set("Height", outHeight);
		parameters->Set("RTXValue", 0);
		if (reinterpret_cast<NGXResult (*)(NGXParameter*)>(ask)(parameters) != NGX_SUCCESS)
			return;
		const uint32_t told[4] = { parameters->GetOr("DLSS.Get.Dynamic.Min.Render.Width", 0u), parameters->GetOr("DLSS.Get.Dynamic.Min.Render.Height", 0u),
			parameters->GetOr("DLSS.Get.Dynamic.Max.Render.Width", 0u), parameters->GetOr("DLSS.Get.Dynamic.Max.Render.Height", 0u) };
		if (told[0] == 0u || told[1] == 0u || told[2] < told[0] || told[3] < told[1])
			return;
		std::copy(told, told + 2, least);
		std::copy(told + 2, told + 4, most);
	}
	static int32_t Flags(const OptiUpscale& u) noexcept
	{
		const bool hdr = (u.flags & OptiUpscale_Hdr) != 0u;
		return MotionAtRenderSize | ((u.flags & OptiUpscale_InvertedDepth) ? InvertedDepth : 0) | ((u.flags & OptiUpscale_JitteredMV) ? JitteredMotion : 0) |
			(hdr ? Hdr : 0) | (hdr && ((u.flags & OptiUpscale_AutoExposure) || !u.exposure.resource) ? AutoExposure : 0);
	}
	static bool Failed(const char* what, NGXResult r, std::string& why)
	{
		char text[96];
		std::snprintf(text, sizeof(text), "%s gave 0x%08X%s", what, r, r == NGX_FAIL_FEATURE_NOT_SUPPORTED ? ", it doesn't run on this graphics card" :
			r == (NGX_FAIL | 12u) ? ", the driver is too old for it" : "");
		why = text;
		return false;
	}

	std::shared_ptr<Ngx> ngx;
	NGXParameter* parameters = nullptr;
	void* feature = nullptr;
	uint32_t width = 0u, height = 0u, outWidth = 0u, outHeight = 0u, least[2]{}, most[2]{};
	int32_t flags = 0;
};

bool Load(const std::wstring& file, NgxCalls& calls) noexcept
{
	// It stays loaded: the driver's part of it has threads
	const HMODULE dll = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	const auto get = [&](auto& f, const char* name) {
		f = dll ? reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(dll, name)) : nullptr;
		return f != nullptr;
	};
	return get(calls.init, "NVSDK_NGX_D3D12_Init_ProjectID") && get(calls.shutdown, "NVSDK_NGX_D3D12_Shutdown1") && get(calls.parameters, "NVSDK_NGX_D3D12_GetCapabilityParameters") &&
		get(calls.destroy, "NVSDK_NGX_D3D12_DestroyParameters") && get(calls.create, "NVSDK_NGX_D3D12_CreateFeature") && get(calls.evaluate, "NVSDK_NGX_D3D12_EvaluateFeature") &&
		get(calls.release, "NVSDK_NGX_D3D12_ReleaseFeature");
}

NgxPackage gPackage;

bool LoadPackage(const std::wstring& file, NgxCalls& calls) noexcept
{
	const HMODULE dll = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	NgxPackage p;
	const auto get = [&](auto& f, const char* name) {
		f = dll ? reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(dll, name)) : nullptr;
		return f != nullptr;
	};
	if (!get(p.init, "NVSDK_NGX_D3D12_Init_Ext") || !get(p.create, "NVSDK_NGX_D3D12_CreateFeature") || !get(p.evaluate, "NVSDK_NGX_D3D12_EvaluateFeature") ||
		!get(p.release, "NVSDK_NGX_D3D12_ReleaseFeature"))
		return false;
	get(p.shutdown, "NVSDK_NGX_D3D12_Shutdown1");
	get(p.populate, "NVSDK_NGX_D3D12_PopulateParameters_Impl");
	calls = CallsOf(p);
	return true;
}

// The driver's own, where its installer says that it is
bool LoadDrivers(NgxCalls& calls)
{
	static constexpr const wchar_t* kPlaces[][2] = { { L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\Parameters\\NGXCore", L"NGXPath" },
		{ L"SYSTEM\\CurrentControlSet\\Services\\nvlddmkm\\NGXCore", L"NGXPath" }, { L"SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", L"FullPath" } };
	for (const auto& [key, value] : kPlaces)
	{
		wchar_t path[MAX_PATH]{};
		DWORD bytes = sizeof(path);
		if (RegGetValueW(HKEY_LOCAL_MACHINE, key, value, RRF_RT_REG_SZ, nullptr, path, &bytes) != ERROR_SUCCESS || path[0] == 0)
			continue;
		const std::wstring folder = std::wstring(path) + L"\\";
		if (Load(folder + L"_nvngx.dll", calls) || Load(folder + L"nvngx.dll", calls))
			return true;
	}
	return false;
}
} // namespace

NgxCalls CallsOf(const NgxPackage& package) noexcept
{
	gPackage = package;
	NgxCalls calls;
	calls.init = [](const char*, int32_t, const char*, const wchar_t* data, ID3D12Device* device, uint32_t sdk, const NgxFeatureInfo* info) {
		return gPackage.init(0x584D4647u, data, device, sdk, info); // a number of this program's own
	};
	calls.shutdown = package.shutdown;
	calls.parameters = [](NGXParameter** made) {
		auto* const p = new NgxParameters;
		// It is there until the package says something else, as in OptiScaler
		p->Set("SuperSampling.Available", 1);
		p->Set("SuperSampling.FeatureInitResult", 1);
		p->Set("SuperSampling.NeedsUpdatedDriver", 0);
		*made = p;
		return gPackage.populate ? gPackage.populate(p) : NGX_SUCCESS;
	};
	calls.destroy = [](NGXParameter* p) -> NGXResult { return delete static_cast<NgxParameters*>(p), NGX_SUCCESS; };
	calls.create = package.create;
	calls.evaluate = package.evaluate;
	calls.release = package.release;
	return calls;
}

std::wstring FindDlssPackage(const std::wstring& folder)
{
	const auto list = [](const std::wstring& pattern, DWORD kind) {
		std::vector<std::wstring> all;
		WIN32_FIND_DATAW f{};
		const HANDLE find = FindFirstFileW(pattern.c_str(), &f);
		if (find == INVALID_HANDLE_VALUE)
			return all;
		do
			if ((f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == kind && f.cFileName[0] != L'.')
				all.emplace_back(f.cFileName);
		while (FindNextFileW(find, &f));
		FindClose(find);
		std::sort(all.begin(), all.end());
		return all;
	};
	for (const std::wstring& name : list(folder + L"custom\\*", FILE_ATTRIBUTE_DIRECTORY))
	{
		const std::wstring in = folder + L"custom\\" + name + L"\\dlss\\";
		if (const auto dlls = list(in + L"*nvngx.dll", 0u); !dlls.empty())
			return in + dlls.front();
	}
	return {};
}

std::unique_ptr<SrBackend> MakeDlss(ID3D12Device* device, const OptiUpscale& first, const NgxCalls& calls, const std::wstring& folder, uint32_t preset, std::string& why)
{
	auto made = std::make_unique<Dlss>();
	return made->Open(device, first, calls, folder, preset, why) ? std::move(made) : nullptr;
}

std::unique_ptr<SrBackend> MakeDlss(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, uint32_t preset, std::string& why)
{
	if (auto opensr = MakeOpenSr(device, first, folder, preset, why); opensr || !why.empty())
		return opensr;
	static const bool games = GetModuleHandleW(L"_nvngx.dll") || GetModuleHandleW(L"nvngx.dll"); // NGX was there before this: not ours to end
	NgxCalls calls;
	if (const std::wstring package = FindDlssPackage(folder); !package.empty())
	{
		// One that doesn't run on this graphics card says so: nothing else is tried in its place, or nobody would know which one it is
		if (LoadPackage(package, calls))
			return MakeDlss(device, first, calls, package.substr(0u, package.find_last_of(L'\\') + 1u), preset, why);
		why = "the package in XeMFG-SR\\custom doesn't load, or it isn't one of DLSS";
		return nullptr;
	}
	// One for the matrix units of Intel's Arc graphics is made for that folder of OptiScaler's as well. It has FSR 4 in it, too (FsrCards.h), so it has one place
	if (const std::wstring arc = folder + L"arc\\"; GetFileAttributesW((arc + L"nvngx.dll").c_str()) != INVALID_FILE_ATTRIBUTES && HasMatrixUnits(CardOf(device)))
	{
		if (GetFileAttributesW((arc + L"nvngx_dlss.dll").c_str()) == INVALID_FILE_ATTRIBUTES)
		{
			why = "nvngx_dlss.dll isn't in the folder XeMFG-SR\\arc. Get-files.bat gets it, choice Intel Arc";
			return nullptr;
		}
		NoMessageBoxes();
		if (LoadPackage(arc + L"nvngx.dll", calls))
			return MakeDlss(device, first, calls, arc, preset, why);
		why = "the nvngx.dll in XeMFG-SR\\arc doesn't load, or it isn't one of DLSS";
		return nullptr;
	}
	for (const wchar_t* const place : { L"", L"d4r\\" })
		if (Load(folder + place + L"nvngx.dll", calls))
		{
			if (games) // Odd DLSS's passes it on to the driver's
				calls.shutdown = nullptr;
			return MakeDlss(device, first, calls, folder + place, preset, why); // it has DLSS beside it
		}
	if (!LoadDrivers(calls))
	{
		why = "it needs an RTX graphics card with NVIDIA's driver, OpenSR or the whole folder d4r in the folder XeMFG-SR for a Radeon, or an Intel card with matrix units";
		return nullptr;
	}
	if (GetFileAttributesW((folder + L"nvngx_dlss.dll").c_str()) == INVALID_FILE_ATTRIBUTES)
	{
		why = "nvngx_dlss.dll isn't in the folder XeMFG-SR. Get-files.bat gets it";
		return nullptr;
	}
	// The package has Odd DLSS in a folder of its own, for the presets that are its own (HostSettings.h). It reads the networks from NVIDIA's dll above, and the
	// other presets go to the driver as if it weren't there
	if (NgxCalls odd; (preset == 1u || preset == 14u || preset == 15u) && Load(folder + L"odd-dlss\\nvngx.dll", odd))
		calls = odd;
	if (games)
		calls.shutdown = nullptr;
	return MakeDlss(device, first, calls, folder, preset, why);
}

} // namespace xemfg_standalone
