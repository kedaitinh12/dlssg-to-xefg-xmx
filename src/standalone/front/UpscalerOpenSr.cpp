// SPDX-License-Identifier: GPL-3.0-or-later
//
// Making it takes long the first time: it reads the networks out of nvngx_dlss.dll and has the driver compile its kernels. A thread does that,
// and DittoSR upscales until it is there.
#include "UpscalerOpenSr.h"

#include "Front.h"

#include "../../vulkan/VulkanPolicy.h"

#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdio>
#include <mutex>
#include <thread>
#include <type_traits>

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr uint32_t kAmd = 0x1002u;

uint32_t Preset(uint32_t nvidias) noexcept { return nvidias == 12u ? OSR_PRESET_L : nvidias == 13u ? OSR_PRESET_M : OSR_PRESET_K; }

// The thread that makes it and the backend both have this, and whoever is last ends it
struct Making
{
	enum State : uint32_t { Busy, Ready, Failed };

	OsrApi api{};
	ComPtr<ID3D12Device> device;
	std::wstring dlss;
	OsrCreateInfo info{};
	std::atomic<uint32_t> state{ Busy };
	void* context = nullptr;
	std::string why; // when it is Failed

	~Making()
	{
		if (context)
			api.Destroy(context);
	}
	std::string Error(const char* what, int32_t code) const
	{
		char text[256]{}, all[320];
		api.GetLastError(text, sizeof(text));
		std::snprintf(all, sizeof(all), "%s gave %d%s%s", what, code, text[0] != 0 ? ": " : "", text);
		return all;
	}
	void Run() noexcept
	{
		try
		{
			const LUID card = device->GetAdapterLuid();
			int32_t r = api.Check(&card, dlss.c_str());
			if (r != OSR_OK)
				why = Error("OpenSR's check", r);
			else if ((r = api.Create(&info, &context)) != OSR_OK || !context)
			{
				context = nullptr;
				why = Error("making it", r);
				// An RX 6000 and an older nvngx_dlss.dll have K only
				if (info.preset != OSR_PRESET_K)
				{
					info.preset = OSR_PRESET_K;
					if (api.Create(&info, &context) != OSR_OK)
						context = nullptr;
				}
			}
		}
		catch (...)
		{
			context = nullptr;
			why.clear();
		}
		state.store(context ? Ready : Failed, std::memory_order_release);
	}
};

class OpenSr final : public SrBackend
{
public:
	~OpenSr() override = default; // the graphics card is through with it, as with every other one
	const char* Name() const noexcept override { return used ? name : until; }
	bool Fits(const OptiUpscale& u) const noexcept override
	{
		return u.output.width == making->info.output_width && u.output.height == making->info.output_height && u.renderWidth <= making->info.max_render_width &&
			u.renderHeight <= making->info.max_render_height && Flags(u) == making->info.flags;
	}

	bool Open(ID3D12Device* d, const OptiUpscale& first, const OsrApi& api, const std::wstring& folder, uint32_t preset, std::string& why)
	{
		device = d;
		making = std::make_shared<Making>();
		making->api = api;
		making->device = d;
		making->dlss = folder + L"nvngx_dlss.dll";
		OsrCreateInfo& i = making->info;
		i.size = sizeof(i);
		i.preset = Preset(preset);
		i.flags = Flags(first);
		i.backend = OSR_BACKEND_D3D12;
		i.d3d12_device = d;
		i.max_render_width = first.renderWidth;
		i.max_render_height = first.renderHeight;
		i.output_width = first.output.width;
		i.output_height = first.output.height;
		i.dlss_path = making->dlss.c_str();
		i.options = OSR_OPTION_GIVEN | OSR_OPTION_FAST | OSR_OPTION_FILTER_FAST | OSR_OPTION_HISTORY_TEX; // the ones that its own plugin starts with
		std::snprintf(until, sizeof(until), "DittoSR until OpenSR is ready");
		meanwhile = MakeDittoSr(d, first, why);
		std::thread([shared = making] { shared->Run(); }).detach();
		return true;
	}

	uint32_t Record(const OptiUpscale& u, std::string& why) override
	{
		const uint32_t state = making->state.load(std::memory_order_acquire);
		if (state == Making::Ready && !failed)
		{
			if (Evaluate(u))
			{
				if (meanwhile && --left == 0u)
					meanwhile.reset(); // the graphics card can't be at its last picture any more
				return OptiUpscaleResult_Evaluated;
			}
			failed = true;
			used = false;
		}
		else if (state == Making::Failed && !failed)
		{
			failed = true;
			FrontLog("super resolution: OpenSR: %s. DittoSR goes on", making->why.empty() ? "out of memory" : making->why.c_str());
		}
		if (failed)
			std::snprintf(until, sizeof(until), "DittoSR");
		if (!meanwhile || !meanwhile->Fits(u))
			meanwhile = MakeDittoSr(device, u, why);
		return meanwhile ? meanwhile->Record(u, why) : static_cast<uint32_t>(OptiUpscaleResult_Failed);
	}

private:
	bool Evaluate(const OptiUpscale& u)
	{
		OsrFrame f{};
		f.size = sizeof(f);
		f.flags = !used || (u.flags & OptiUpscale_Reset) ? uint32_t{ OSR_FRAME_RESET } : 0u;
		f.render_width = u.renderWidth;
		f.render_height = u.renderHeight;
		f.jitter_x = u.jitterX;
		f.jitter_y = u.jitterY;
		f.mv_scale_x = u.motionScaleX;
		f.mv_scale_y = u.motionScaleY;
		f.pre_exposure = u.preExposure;
		f.color = Texture(u.color); // it moves them to the states it needs and back
		f.depth = Texture(u.depth);
		f.motion = Texture(u.motion);
		if (!(making->info.flags & OSR_CREATE_AUTO_EXPOSURE))
			f.exposure = Texture(u.exposure);
		f.output = Texture(u.output);
		const int32_t r = making->api.Evaluate(making->context, &f, u.commandList);
		if (r != OSR_OK)
		{
			FrontLog("super resolution: OpenSR: %s. DittoSR goes on", making->Error("a picture", r).c_str());
			return false;
		}
		if (!used)
		{
			const uint32_t made = making->info.preset;
			std::snprintf(name, sizeof(name), "DLSS %c by OpenSR", made == OSR_PRESET_L ? 'L' : made == OSR_PRESET_M ? 'M' : 'K');
			if (!making->why.empty())
				FrontLog("super resolution: OpenSR: %s. K goes instead", making->why.c_str());
			FrontLog("super resolution: %s takes over, %ux%u to %ux%u", name, u.renderWidth, u.renderHeight, u.output.width, u.output.height);
		}
		used = true;
		return true;
	}
	static OsrTexture Texture(const OptiFgTexture& t) noexcept { return { t.resource, t.state, 0u, 0u }; }
	static uint32_t Flags(const OptiUpscale& u) noexcept
	{
		return OSR_CREATE_MV_LOW_RES | ((u.flags & OptiUpscale_Hdr) ? uint32_t{ OSR_CREATE_HDR } : 0u) |
			((u.flags & OptiUpscale_InvertedDepth) ? uint32_t{ OSR_CREATE_DEPTH_INVERTED } : 0u) | ((u.flags & OptiUpscale_JitteredMV) ? uint32_t{ OSR_CREATE_MV_JITTERED } : 0u) |
			((u.flags & OptiUpscale_AutoExposure) || !u.exposure.resource ? uint32_t{ OSR_CREATE_AUTO_EXPOSURE } : 0u);
	}

	ID3D12Device* device = nullptr;
	std::shared_ptr<Making> making;
	std::unique_ptr<SrBackend> meanwhile;
	uint32_t left = 16u; // calls until the one from before can go
	bool used = false, failed = false;
	char name[48]{}, until[48]{};
};
} // namespace

Card CardOf(ID3D12Device* device) noexcept
{
	const HMODULE dxgi = GetModuleHandleW(L"dxgi.dll"); // the front doesn't import it
	const auto make = reinterpret_cast<HRESULT(WINAPI*)(REFIID, void**)>(dxgi ? GetProcAddress(dxgi, "CreateDXGIFactory1") : nullptr);
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter> adapter;
	DXGI_ADAPTER_DESC d{};
	Card card;
	if (!make || FAILED(make(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))) || FAILED(adapter->GetDesc(&d)))
		return card;
	card.vendor = d.VendorId;
	card.device = d.DeviceId;
	WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, card.name, static_cast<int>(sizeof(card.name) - 1u), nullptr, nullptr);
	return card;
}

bool HasMatrixUnits(const Card& card) noexcept { return VulkanPolicy::HasMatrixUnits(VulkanPolicy::ClassifyIntelArch(card.vendor, card.device, card.name)); }

void NoMessageBoxes() noexcept
{
	if (!GetEnvironmentVariableW(L"FSR4_XMX_NO_DIALOG", nullptr, 0u))
		SetEnvironmentVariableW(L"FSR4_XMX_NO_DIALOG", L"1");
}

std::unique_ptr<SrBackend> MakeOpenSr(ID3D12Device* device, const OptiUpscale& first, const OsrApi& api, const std::wstring& folder, uint32_t preset, std::string& why)
{
	auto made = std::make_unique<OpenSr>();
	return made->Open(device, first, api, folder, preset, why) ? std::move(made) : nullptr;
}

std::unique_ptr<SrBackend> MakeOpenSr(ID3D12Device* device, const OptiUpscale& first, const std::wstring& folder, uint32_t preset, std::string& why)
{
	const std::wstring file = folder + L"OpenSrRuntime.dll";
	if (GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES || CardOf(device).vendor != kAmd)
		return nullptr;
	if (GetFileAttributesW((folder + L"nvngx_dlss.dll").c_str()) == INVALID_FILE_ATTRIBUTES)
	{
		why = "OpenSR reads the networks from nvngx_dlss.dll, which isn't in the folder XeMFG-SR";
		return nullptr;
	}
	const HMODULE dll = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); // it stays loaded, like the others
	const auto get = reinterpret_cast<PFN_OsrGetApi>(dll ? GetProcAddress(dll, "OsrGetApi") : nullptr);
	OsrApi api{};
	if (!get || get(OSR_ABI_VERSION, &api) != OSR_OK || !api.Check || !api.Create || !api.Destroy || !api.Evaluate || !api.GetLastError)
	{
		why = "this OpenSrRuntime.dll can't be used";
		return nullptr;
	}
	return MakeOpenSr(device, first, api, folder, preset, why);
}

} // namespace xemfg_standalone
