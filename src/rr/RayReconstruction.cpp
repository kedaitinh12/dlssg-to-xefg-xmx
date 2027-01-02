// SPDX-License-Identifier: GPL-3.0-only
//
// What the calls mean and how AMD's denoiser is asked is after d4r's native D3D12 route (tools/windows/fsr_rr_backend.cpp, rr_ngx_snapshot.h,
// Copyright 2026 countervolts and the d4r contributors, GPL-3.0-only). Here everything goes onto the game's own command list, and nothing waits.
#include "RayReconstruction.h"
#include "RrHost.h"
#include "RrMath.h"
#include "RrShaders.h"
#include "RrSizes.h"
#include "RrSwitches.h"

#include "../D3DCompilerLoader.h"
#include "../HudShaderCache.h"
#include "../HudTierPolicy.h"
#include "../Log.h"
#include "../MfgPort/AdapterIdentity.h"
#include "../RealVendor.h"
#include "../RealVendorPolicy.h"
#include "../StackRoom.h"
#include "../Util.h"
#include "../WineCompat.h"
#include "../recording/Recording.h"
#include "../standalone/front/Upscaler.h"

#include "../../third_party/ffx_api/api/include/dx12/ffx_api_dx12.h"
#include "../../third_party/ffx_api/denoisers/include/ffx_denoiser.h"

#include <Windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <future>
#include <iterator>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace rr
{
namespace
{
constexpr uint32_t kSlots = 16u; // pictures until the graphics card can't be at one any more
constexpr uint64_t kStillInUse = 3000u; // ms, after which nothing that has been let go is
constexpr float kFar = 1.0e6f;

struct Feature;
struct Gone // what the graphics card may still be at
{
	uint64_t at = 0u;
	std::shared_ptr<void> what;
};
// Never taken down: Direct3D may be gone by the time that a dll's own things are
struct Ours; // our own passes' shaders, for a device
struct All
{
	std::mutex mutex;
	ComPtr<ID3D12Device> oursOf;
	std::shared_future<std::shared_ptr<const Ours>> ours;
	Status status;
	std::vector<Gone> gone;
	std::vector<std::unique_ptr<Feature>> features;
};
All& all = *new All;

void Tidy() noexcept
{
	const uint64_t now = GetTickCount64();
	std::erase_if(all.gone, [&](const Gone& g) { return now - g.at > kStillInUse; });
}
template <class T> void LetGo(T&& what)
{
	all.gone.push_back({ GetTickCount64(), std::make_shared<std::decay_t<T>>(std::forward<T>(what)) });
}

// AMD's dlls ask DXGI whose graphics card it is, and OptiScaler says NVIDIA's to whoever offers ray reconstruction
class AsItIs
{
public:
	explicit AsItIs(ID3D12Device* device) : AsItIs(device, adapter_identity::Probe(device->GetAdapterLuid())) {}

private:
	template <class Ids> AsItIs(ID3D12Device* device, const Ids& ids)
		: scope(device, ids.vendorId == RealVendorPolicy::kAmdVendorId && ids.dxgiVendorId != ids.vendorId && !RealVendor::IsDisabledByEnv(),
			ids.vendorId << 16 | (ids.deviceId & 0xFFFFu), ids.dxgiVendorId) {}
	RealVendor::Scope scope;
};

// ---- AMD's dlls -----------------------------------------------------------------------------------------------------------------------------

struct Denoiser
{
	PfnFfxCreateContext create = nullptr;
	PfnFfxDestroyContext destroy = nullptr;
	PfnFfxConfigure configure = nullptr;
	PfnFfxQuery query = nullptr;
	PfnFfxDispatch dispatch = nullptr;

	// It stays loaded
	bool Load(std::string& why)
	{
		if (dispatch)
			return true;
		constexpr const wchar_t* kFile = L"amd_fidelityfx_denoiser_dx12.dll";
		const auto path = Find(kFile);
		const HMODULE dll = path.empty() ? GetModuleHandleW(kFile) : LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!dll)
		{
			why = path.empty() ? "amd_fidelityfx_denoiser_dx12.dll isn't in the mod's folder rr" : "amd_fidelityfx_denoiser_dx12.dll doesn't load";
			return false;
		}
		const auto get = [&](auto& f, const char* name) { return (f = reinterpret_cast<std::decay_t<decltype(f)>>(reinterpret_cast<void*>(GetProcAddress(dll, name)))) != nullptr; };
		if (get(create, "ffxCreateContext") && get(destroy, "ffxDestroyContext") && get(configure, "ffxConfigure") && get(query, "ffxQuery") && get(dispatch, "ffxDispatch"))
			return true;
		dispatch = nullptr;
		why = "amd_fidelityfx_denoiser_dx12.dll isn't AMD's";
		return false;
	}

	// The denoisers that it has for this graphics card
	bool Offers(ID3D12Device* device, uint64_t& id, std::string& name, std::string& why) const
	{
		uint64_t count = 0u;
		ffxQueryDescGetVersions q{};
		q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
		q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_DENOISER;
		q.device = device;
		q.outputCount = &count;
		if (query(nullptr, &q.header) == FFX_API_RETURN_OK && count != 0u)
		{
			std::vector<uint64_t> ids(static_cast<size_t>(count));
			std::vector<const char*> names(static_cast<size_t>(count));
			q.versionIds = ids.data();
			q.versionNames = names.data();
			if (query(nullptr, &q.header) == FFX_API_RETURN_OK && count != 0u)
			{
				id = ids[0];
				name = names[0] ? names[0] : "";
				return true;
			}
		}
		why = "AMD has no FSR Ray Regeneration for this graphics card and driver: it takes an RX 9000";
		// The denoiser asks AMD's driver whether it has 8-bit floats. OptiScaler answers in its place when the player has told it which FSR 4 the card can
		// do, and under Proton always, and says that it has them to FSR alone (found by d4r, patches/optiscaler-windows/0008)
		if (const auto ids = adapter_identity::Probe(device->GetAdapterLuid()); ids.vendorId == RealVendorPolicy::kAmdVendorId && ids.deviceId >= 0x7550u && ids.deviceId <= 0x75FFu)
			why = WineCompat::IsWineOrProton() ?
				"AMD's FSR Ray Regeneration doesn't see what this RX 9000 can do. Under Proton OptiScaler answers for the driver" :
				"AMD's FSR Ray Regeneration doesn't see what this RX 9000 can do. Set Fsr4GpuSupport=auto in OptiScaler.ini, or get a newer driver";
		return false;
	}
};
Denoiser denoiser;

struct Context // of the denoiser
{
	ffxContext of = nullptr;
	Context() = default;
	Context(Context&& o) noexcept : of(std::exchange(o.of, nullptr)) {}
	Context& operator=(Context&& o) noexcept { std::swap(of, o.of); return *this; }
	~Context() { if (of) denoiser.destroy(&of, nullptr); }
};

// OptiScaler takes the upscaler's dll for its own when it is loaded or called by its name, and would do the upscaling itself, inside of this one.
// With another name it's left alone, and still told what graphics card there is
std::wstring UpscalerDll(std::string& why)
{
	auto path = Find(L"amd_fidelityfx_upscaler_dx12_rr.dll");
	if (path.empty())
	{
		const auto from = Find(L"amd_fidelityfx_upscaler_dx12.dll");
		if (from.empty())
		{
			why = "amd_fidelityfx_upscaler_dx12.dll isn't in the mod's folder rr";
			return {};
		}
		path = from.parent_path() / L"amd_fidelityfx_upscaler_dx12_rr.dll";
		if (!CopyFileW(from.c_str(), path.c_str(), TRUE) && GetLastError() != ERROR_FILE_EXISTS)
		{
			why = "amd_fidelityfx_upscaler_dx12.dll can't be copied to amd_fidelityfx_upscaler_dx12_rr.dll beside it";
			return {};
		}
	}
	return path.wstring();
}

// ---- Shaders and textures -------------------------------------------------------------------------------------------------------------------

bool IsUnorm(DXGI_FORMAT f) noexcept
{
	switch (ReadAs(f))
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R16G16B16A16_UNORM: return true;
	default: return false;
	}
}

enum Texture : uint32_t
{
	LinearDepth, Moved, NormalRoughness, DiffuseColor, SpecularColor, NoisyDiffuse, NoisySpecular, Rest, HardDepth, // the first pass writes these
	CleanDiffuse, CleanSpecular, // the denoiser
	Composed,                    // the second pass
	kTextures
};

struct Passes
{
	static constexpr uint32_t kFirst = kInputs + 9u, kSecond = 7u + 1u, kViews = kFirst + kSecond;
	static constexpr uint32_t kConstants = (sizeof(Constants) + 255u) & ~255u;
	// What all of a device's share
	struct Shaders
	{
		ComPtr<ID3D12RootSignature> root[2];
		ComPtr<ID3D12PipelineState> pipeline[2];
		bool Make(ID3D12Device* device, std::string& why)
		{
			struct { const char* source; size_t length; const char* entry; UINT srvs, uavs; } const kPasses[2] = {
				{ kRrPrepareHlsl, sizeof(kRrPrepareHlsl) - 1, "PrepareCS", kInputs, 9u },
				{ kRrComposeHlsl, sizeof(kRrComposeHlsl) - 1, "ComposeCS", 7u, 1u },
			};
			for (uint32_t i = 0; i < 2u; ++i)
			{
				const auto& pass = kPasses[i];
				const D3D12_DESCRIPTOR_RANGE ranges[2] = {
					{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, pass.srvs, 0u, 0u, 0u },
					{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, pass.uavs, 0u, 0u, pass.srvs },
				};
				D3D12_ROOT_PARAMETER p[3]{};
				p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
				p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
				p[1].DescriptorTable = { 2u, ranges };
				p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; // the second pass counts there
				p[2].Descriptor.ShaderRegister = 1u;
				const D3D12_ROOT_SIGNATURE_DESC rd{ i == 1u ? 3u : 2u, p };
				ComPtr<ID3DBlob> blob, error, code;
				if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
					FAILED(device->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root[i]))))
					return why = "a root signature can't be made", false;
				D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
				pd.pRootSignature = root[i].Get();
				const auto hit = hud_shaders::FindPrecompiledHudShader(pass.source, pass.length, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3);
				pd.CS = { hit.bytes, hit.size };
				if (!hit.bytes)
				{
					const auto compile = LoadSystemD3DCompile();
					if (!compile || FAILED(compile(pass.source, pass.length, "RayReconstruction.hlsl", nullptr, nullptr, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
						return why = std::string("a shader doesn't compile: ") + (error ? static_cast<const char*>(error->GetBufferPointer()) : "no d3dcompiler_47.dll"), false;
					pd.CS = { code->GetBufferPointer(), code->GetBufferSize() };
				}
				if (FAILED(device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipeline[i]))))
					return why = "a shader can't be used", false;
			}
			return true;
		}
	} shaders;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12Resource> constants, texture[kTextures];
	ComPtr<ID3D12Resource> count, counted; // the points that the denoiser broke, of all pictures, and what it was after each of the last ones
	uint8_t* mapped = nullptr;
	const uint32_t* broken = nullptr;
	uint32_t step = 0u;

	bool Make(ID3D12Device* device, const Shaders& made, uint32_t width, uint32_t height, std::string& why)
	{
		shaders = made;
		const D3D12_DESCRIPTOR_HEAP_DESC hd{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSlots * kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
		if (FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap))))
			return why = "out of memory", false;
		step = device->GetDescriptorHandleIncrementSize(hd.Type);

		D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_UPLOAD };
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = uint64_t{ kSlots } * kConstants;
		d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&constants))) ||
			FAILED(constants->Map(0u, nullptr, reinterpret_cast<void**>(&mapped))))
			return why = "out of memory", false;
		hp.Type = D3D12_HEAP_TYPE_READBACK;
		d.Width = uint64_t{ kSlots } * sizeof(uint32_t);
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&counted))) ||
			FAILED(counted->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint32_t**>(&broken)))))
			return why = "out of memory", false;
		hp.Type = D3D12_HEAP_TYPE_DEFAULT;
		d.Width = 256u;
		d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&count))))
			return why = "out of video memory", false;
		return Textures(device, width, height, why);
	}
	// For pictures of up to this size. None of them has anything in it that the next picture needs
	bool Textures(ID3D12Device* device, uint32_t width, uint32_t height, std::string& why)
	{
		const D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = width;
		d.Height = height;
		d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		for (uint32_t i = 0; i < kTextures; ++i)
		{
			d.Format = i == LinearDepth || i == HardDepth ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT;
			if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&texture[i]))))
				return why = "out of video memory", false;
			wchar_t name[48];
			swprintf_s(name, L"dlssg-to-xefg ray reconstruction %u", i);
			texture[i]->SetName(name);
		}
		return true;
	}

	struct View
	{
		ID3D12Resource* of;
		DXGI_FORMAT as;
	};
	void Dispatch(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint32_t which, uint32_t slot, const View* views, uint32_t srvs, uint32_t uavs, uint32_t width, uint32_t height)
	{
		const uint64_t at = (uint64_t{ slot } * kViews + which * kFirst) * step;
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(at);
		for (uint32_t i = 0; i < srvs + uavs; ++i, cpu.ptr += step)
		{
			if (i < srvs)
			{
				D3D12_SHADER_RESOURCE_VIEW_DESC s{ views[i].as, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
				s.Texture2D.MipLevels = 1u;
				device->CreateShaderResourceView(views[i].of, &s, cpu); // of none: all 0
				continue;
			}
			D3D12_UNORDERED_ACCESS_VIEW_DESC u{ views[i].as, D3D12_UAV_DIMENSION_TEXTURE2D };
			device->CreateUnorderedAccessView(views[i].of, nullptr, &u, cpu);
		}
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
		gpu.ptr += at;
		ID3D12DescriptorHeap* const heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1u, heaps);
		list->SetComputeRootSignature(shaders.root[which].Get());
		list->SetPipelineState(shaders.pipeline[which].Get());
		list->SetComputeRootConstantBufferView(0u, constants->GetGPUVirtualAddress() + uint64_t{ slot } * kConstants);
		list->SetComputeRootDescriptorTable(1u, gpu);
		if (which == 1u)
			list->SetComputeRootUnorderedAccessView(2u, count->GetGPUVirtualAddress());
		list->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
	}
	// Where the count stands after this picture
	void Note(ID3D12GraphicsCommandList* list, uint32_t slot)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { count.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
		list->ResourceBarrier(1u, &b);
		list->CopyBufferRegion(counted.Get(), uint64_t{ slot } * sizeof(uint32_t), count.Get(), 0u, sizeof(uint32_t));
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1u, &b);
	}
};

// ---- One of the game's ray reconstructions --------------------------------------------------------------------------------------------------

struct Feature final : NGXHandle
{
	ComPtr<ID3D12Device> device;
	Passes passes;
	Size said, out;    // what the game draws by its own word when it made this, and the output
	Room room;         // what there is room for
	bool lost = false; // there was no video memory for more
	uint32_t flags = 0u, hardwareDepth = 0u, roughnessMode = 0u;
	uint64_t denoiserId = 0u;
	std::string denoiserName;

	Context context;
	uint32_t signals = 0u;
	int stability = -1;      // what the context has been told
	std::string broken;      // why it doesn't denoise any more
	HudTier::SteadyInput steadySpecularHit, steadyDiffuseHit;
	Chosen chosen;           // of the game's, for the last picture
	bool saidChosen = false; // in the log

	std::unique_ptr<xemfg_standalone::SrBackend> upscaler;
	std::wstring upscalerDll;
	uint32_t before[2]{}; // the size of the last picture
	bool sizesChange = false;

	uint64_t pictures = 0u;
	bool told = false; // the log what the game gives
	Matrix worldToView{};
	bool hasView = false;
	float jitter[2]{};
	uint32_t brokenBefore = 0u, brokenInARow = 0u; // where the count stood, and the pictures one after the other in which it rose
	uint64_t emptied = 0u;                         // the picture at which the denoiser's history was let go for it
	uint64_t shown = 0u; // ms

	NGXResult Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& p);
	bool Denoise(ID3D12GraphicsCommandList* list, uint32_t w, uint32_t h, uint32_t wanted, const Constants& c, const Matrix& view, const Matrix& viewToClip,
		const Matrix& viewToWorld, const Matrix& before, bool reset, std::string& why);
	bool Upscale(ID3D12GraphicsCommandList* list, const NGXParameter& p, uint32_t w, uint32_t h, const Camera& camera, bool reset, std::string& why);
};

bool MatrixOf(const NGXParameter& p, const char* name, Matrix& to) noexcept
{
	void* from = nullptr;
	if (p.Get(name, &from) != NGX_SUCCESS || !from)
		return false;
	to = ToMatrix(static_cast<const float*>(from));
	return std::all_of(to.begin(), to.end(), [](double v) { return std::isfinite(v); }) && std::any_of(to.begin(), to.end(), [](double v) { return v != 0.0; });
}

// Whether this is a game of which it is known that what it gives isn't to be used as it is
bool InMisleadingGame() noexcept
{
	static const bool is = []() noexcept {
		wchar_t path[MAX_PATH]{};
		const DWORD length = GetModuleFileNameW(nullptr, path, MAX_PATH);
		if (length == 0u || length >= MAX_PATH)
			return false;
		std::wstring_view name(path, length);
		name.remove_prefix((std::min)(name.find_last_of(L"\\/") + 1u, name.size()));
		for (wchar_t& c : path)
			if (c >= L'A' && c <= L'Z') c = static_cast<wchar_t>(c - L'A' + L'a');
		return GuidesMislead(name);
	}();
	return is;
}

NGXResult Feature::Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& p)
{
	struct { const char *name, *other, *base, *otherBase; } constexpr kInputNames[kInputs] = {
		{ "Color", nullptr, "DLSS.Input.Color.Subrect.Base" },
		{ "Depth", nullptr, "DLSS.Input.Depth.Subrect.Base" },
		{ "MotionVectors", nullptr, "DLSS.Input.MV.Subrect.Base" },
		{ "GBuffer.Normals", nullptr, "DLSS.Input.Normals.Subrect.Base" },
		{ "GBuffer.Roughness", nullptr, "DLSS.Input.Roughness.Subrect.Base" },
		{ "DLSS.Input.DiffuseAlbedo", "GBuffer.DiffuseAlbedo", "DLSS.Input.DiffuseAlbedo.Subrect.Base" },
		{ "DLSS.Input.SpecularAlbedo", "GBuffer.SpecularAlbedo", "DLSS.Input.SpecularAlbedo.Subrect.Base" },
		{ "DLSSD.SpecularHitDistance", "DLSSD.SpecularRayDirectionHitDistance", nullptr },
		{ "DLSSD.DiffuseHitDistance", "DLSSD.DiffuseRayDirectionHitDistance", nullptr },
		{ "DLSSD.ColorBeforeParticles", nullptr, "DLSSD.ColorBeforeParticles.Subrect.Base" },
		// 0 .. 1. The other one goes from -1, for what should be held longer, to 1: only what is above 0 counts here
		{ "DLSS.Input.Bias.Current.Color.Mask", "DLSSD.ResponsivityMask", "DLSS.Input.Bias.Current.Color.Subrect.Base", "DLSSD.ResponsivityMask.Subrect.Base" },
	};
	const float marked = static_cast<float>(std::clamp(options.marked.load(std::memory_order_relaxed), 0, 100)) / 100.0f;
	const auto size = [&](const char* name, uint32_t whole) { const uint32_t v = p.GetOr<uint32_t>(name, 0u); return v ? v : whole; };
	const Size drawn{ size("DLSS.Render.Subrect.Dimensions.Width", said.width), size("DLSS.Render.Subrect.Dimensions.Height", said.height) };
	Size taken;
	if (!Take(drawn, out, taken))
	{
		all.status.why = TooLarge(drawn, out);
		return NGX_FAIL_INVALID_PARAMETER;
	}
	const uint32_t w = taken.width, h = taken.height;

	Constants c{};
	ID3D12Resource* in[kInputs]{};
	bool rayDirection[kInputs]{};
	for (uint32_t i = 0; i < kInputs; ++i)
	{
		if (i == Marked && marked == 0.0f)
			continue;
		const char *used = kInputNames[i].name, *corner = kInputNames[i].base;
		in[i] = Resource(p, used);
		if (!in[i] && kInputNames[i].other && (in[i] = Resource(p, kInputNames[i].other)) != nullptr)
		{
			used = kInputNames[i].other;
			corner = kInputNames[i].otherBase ? kInputNames[i].otherBase : corner;
			rayDirection[i] = true;
		}
		const std::string base = corner ? corner : std::string(used) + ".Subrect.Base";
		const uint32_t x = p.GetOr<uint32_t>((base + ".X").c_str(), 0u), y = p.GetOr<uint32_t>((base + ".Y").c_str(), 0u);
		if (!in[i])
			continue;
		const D3D12_RESOURCE_DESC d = in[i]->GetDesc();
		const bool wide = i == Motion && !(flags & 2u);
		if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1u || (d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
			uint64_t{ x } + (wide ? out.width : w) > d.Width || uint64_t{ y } + (wide ? out.height : h) > d.Height || x > 0xFFFFu || y > 0xFFFFu || (i == Marked && IsWhole(d.Format)))
			in[i] = nullptr;
		c.base[i] = x | y << 16;
	}
	ID3D12Resource* const output = Resource(p, "Output");
	if (!in[Color] || !in[Depth] || !in[Motion] || !output || p.GetOr<uint32_t>("DLSS.Output.Subrect.Base.X", 0u) ||
		p.GetOr<uint32_t>("DLSS.Output.Subrect.Base.Y", 0u))
	{
		all.status.why = "a texture is missing, or has another size than the game said";
		return NGX_FAIL_INVALID_PARAMETER;
	}
	if (!room.Takes(taken) && !lost)
	{
		const Size had = room.has, is = room.Grow(taken, out);
		auto old = std::to_array(passes.texture);
		std::string why;
		lost = !passes.Textures(device.Get(), is.width, is.height, why);
		LetGo(std::move(old));
		if (context.of)
			LetGo(std::exchange(context, Context{})); // it was made for the size before, and its history goes with it
		Log::Info("Ray reconstruction: {}{}", Larger(taken, had, is), lost ? ", but there is no video memory for it" : "");
	}
	if (lost)
	{
		all.status.why = "out of video memory for the larger pictures that the game draws now";
		return NGX_FAIL;
	}

	// What the denoiser needs beside the light
	std::string why = broken;
	Matrix view{}, viewToClip{}, viewToWorld{}, clipToView{};
	const bool hasClip = MatrixOf(p, "ViewToClipMatrix", viewToClip) && Invert(viewToClip, clipToView);
	const bool hasMatrices = MatrixOf(p, "WorldToViewMatrix", view) && Invert(view, viewToWorld) && hasClip;
	if (why.empty() && !hasMatrices)
		why = "the game doesn't give its camera";
	else if (why.empty() && (!in[Normals] || !in[DiffuseAlbedo] || !in[SpecularAlbedo]))
		why = "the game doesn't give normals and albedos";
	const bool reset = p.GetOr<uint32_t>("Reset", 0u) != 0u || pictures == 0u;
	const Matrix previousView = hasView && !reset ? worldToView : view;

	const Guides given{ steadySpecularHit.Use(in[SpecularHit] != nullptr), steadyDiffuseHit.Use(in[DiffuseHit] != nullptr), in[BeforeParticles] != nullptr };
	const Chosen use = Choose({ options.diffuse.load(std::memory_order_relaxed), options.reflections.load(std::memory_order_relaxed), options.particles.load(std::memory_order_relaxed) },
		given, InMisleadingGame());
	if (!std::exchange(saidChosen, true) || !(use == chosen))
	{
		chosen = use;
		const auto part = [](const char* what, bool gives, bool used) { return std::string(what) + (used ? ": the game's" : gives ? ": not used" : ": none"); };
		all.status.guides = part("reflections' lengths", given.specularHit, use.specularHit) + ", " +
			(use.estimated ? std::string("diffuse light's: ") + (use.fromReflections ? "the reflections'" : "by the distance") : part("diffuse light's", given.diffuseHit, use.diffuseHit)) + ", " +
			part("picture before particles", given.beforeParticles, use.beforeParticles);
		Log::Info("Ray reconstruction: {}", all.status.guides);
	}
	const bool specularHit = use.specularHit, diffuseHit = use.diffuseHit;
	const bool inNormals = p.GetOr<uint32_t>("DLSS.Roughness.Mode", roughnessMode) == 1u && !in[Roughness];
	const bool inverted = (flags & 8u) != 0u;
	const Camera camera = hasClip ? CameraOf(viewToClip, inverted) : Camera{};
	const Matrix viewToPrevious = Multiply(viewToWorld, previousView);
	for (size_t i = 0; i < 16u; ++i)
	{
		c.clipToView[i] = static_cast<float>(clipToView[i]);
		c.viewToPreviousView[i] = static_cast<float>(viewToPrevious[i]);
		c.viewToClip[i] = static_cast<float>(viewToClip[i]);
	}
	c.size[0] = static_cast<float>(w);
	c.size[1] = static_cast<float>(h);
	c.size[2] = 1.0f / c.size[0];
	c.size[3] = 1.0f / c.size[1];
	c.motionSize[0] = flags & 2u ? w : out.width;
	c.motionSize[1] = flags & 2u ? h : out.height;
	const float now[2] = { Finite(p.GetOr<float>("Jitter.Offset.X", 0.0f), 0.0f), Finite(p.GetOr<float>("Jitter.Offset.Y", 0.0f), 0.0f) };
	const float scale[2] = { Finite(p.GetOr<float>("MV.Scale.X", 1.0f), 1.0f), Finite(p.GetOr<float>("MV.Scale.Y", 1.0f), 1.0f) };
	for (int i = 0; i < 2; ++i)
	{
		c.motion[i] = scale[i] / static_cast<float>(c.motionSize[i]);
		if ((flags & 4u) && !reset)
			c.motion[2 + i] = (now[i] - jitter[i]) * c.size[2 + i]; // as FSR takes the jitter out of vectors that have it
		jitter[i] = now[i];
	}
	c.depth[0] = camera.side;
	c.depth[1] = inverted ? 0.0f : 1.0f;
	c.depth[2] = kFar;
	c.split[0] = static_cast<float>(std::clamp(options.detail.load(std::memory_order_relaxed), 0, 50)) / 100.0f;
	c.split[1] = 0.1f;
	c.split[2] = 1.0f;
	c.split[3] = in[Marked] ? marked : 0.0f;
	c.flags = (p.GetOr<uint32_t>("DLSS.Use.HW.Depth", hardwareDepth) ? HardwareDepth : 0u) | (inNormals ? RoughnessInNormals : 0u) |
		(specularHit ? HasSpecularHit : 0u) | (rayDirection[SpecularHit] ? SpecularHitInW : 0u) | (diffuseHit ? HasDiffuseHit : 0u) |
		(rayDirection[DiffuseHit] ? DiffuseHitInW : 0u) | (in[Normals] && IsUnorm(in[Normals]->GetDesc().Format) ? NormalsUnorm : 0u) |
		(use.beforeParticles ? HasBeforeParticles : 0u) | (use.estimated ? DiffuseHitEstimated : 0u) | (use.fromReflections ? DiffuseHitFromReflections : 0u) |
		(why.empty() ? 0u : NothingToDenoise);

	const uint32_t slot = static_cast<uint32_t>(pictures++ % kSlots);
	// How many points the denoiser gave as no number, or without an end, kSlots pictures ago. The picture has the light from before the denoiser there.
	// Where they come in one picture after the other they are in its history. That begins anew then, and not again before it can be seen whether it helped
	bool empty = false;
	if (pictures > kSlots)
	{
		const uint32_t stands = passes.broken[slot], more = stands - std::exchange(brokenBefore, stands);
		brokenInARow = more ? brokenInARow + 1u : 0u;
		all.status.mended += more;
		if (brokenInARow >= 4u && (emptied == 0u || pictures - emptied > 2u * kSlots))
		{
			empty = true;
			emptied = pictures;
			brokenInARow = 0u;
			if (all.status.resets++ == 0u)
				Log::Warn("Ray reconstruction: the denoiser gives points that aren't numbers, {} in one picture. Its history begins anew", more);
		}
	}
	std::memcpy(passes.mapped + size_t{ slot } * Passes::kConstants, &c, sizeof(c));

	Passes::View first[Passes::kFirst];
	for (uint32_t i = 0; i < kInputs; ++i)
		first[i] = { in[i], in[i] ? ReadAs(in[i]->GetDesc().Format) : DXGI_FORMAT_R16G16B16A16_FLOAT };
	for (uint32_t i = 0; i < 9u; ++i)
		first[kInputs + i] = { passes.texture[i].Get(), i == LinearDepth || i == HardDepth ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT };
	passes.Dispatch(device.Get(), list, 0u, slot, first, kInputs, 9u, w, h);

	// Written, then read until the end
	const auto change = [&](uint32_t from, uint32_t to, D3D12_RESOURCE_STATES was, D3D12_RESOURCE_STATES is) {
		D3D12_RESOURCE_BARRIER b[kTextures]{};
		for (uint32_t i = from; i <= to; ++i)
			b[i - from].Transition = { passes.texture[i].Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, was, is };
		list->ResourceBarrier(to - from + 1u, b);
	};
	constexpr auto kWritten = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	change(LinearDepth, HardDepth, kWritten, kRead);

	bool denoised = false;
	if (why.empty())
	{
		const uint32_t wanted = (diffuseHit || use.estimated ? FFX_DENOISER_SIGNAL_INDIRECT_DIFFUSE : FFX_DENOISER_SIGNAL_DIRECT_DIFFUSE) |
			(specularHit ? FFX_DENOISER_SIGNAL_INDIRECT_SPECULAR : FFX_DENOISER_SIGNAL_DIRECT_SPECULAR);
		denoised = Denoise(list, w, h, wanted, c, view, viewToClip, viewToWorld, previousView, reset || empty, why);
		if (!denoised)
		{
			broken = why;
			Log::Error("Ray reconstruction: {}. The picture is only upscaled from here on", why);
		}
	}
	change(CleanDiffuse, CleanSpecular, kWritten, kRead);
	const uint32_t clean[2] = { denoised ? CleanDiffuse : NoisyDiffuse, denoised ? CleanSpecular : NoisySpecular };
	const uint32_t read[7] = { clean[0], clean[1], DiffuseColor, SpecularColor, Rest, NoisyDiffuse, NoisySpecular };
	Passes::View second[Passes::kSecond];
	for (uint32_t i = 0; i < 7u; ++i)
		second[i] = { passes.texture[read[i]].Get(), DXGI_FORMAT_R16G16B16A16_FLOAT };
	second[7] = { passes.texture[Composed].Get(), DXGI_FORMAT_R16G16B16A16_FLOAT };
	passes.Dispatch(device.Get(), list, 1u, slot, second, 7u, 1u, w, h);
	passes.Note(list, slot);
	change(Composed, Composed, kWritten, kRead);

	worldToView = view;
	hasView = hasMatrices;
	std::string whyNot;
	const bool upscaled = Upscale(list, p, w, h, camera, reset, whyNot);
	change(LinearDepth, Composed, kRead, kWritten);

	Status& status = all.status;
	status.denoiser = context.of ? denoiserName : "";
	status.upscaler = upscaler ? upscaler->Name() : "";
	status.why = upscaled ? why : whyNot;
	status.width = w;
	status.height = h;
	status.outWidth = out.width;
	status.outHeight = out.height;
	++(denoised ? status.denoised : status.plain);
	return upscaled ? NGX_SUCCESS : NGX_FAIL;
}

bool Feature::Denoise(ID3D12GraphicsCommandList* list, uint32_t w, uint32_t h, uint32_t wanted, const Constants& c, const Matrix& view, const Matrix& viewToClip,
	const Matrix& viewToWorld, const Matrix& previousView, bool reset, std::string& why)
{
	const auto said = [&](const char* what, ffxReturnCode_t r) { return why = std::string(what) + " gave " + std::to_string(r), false; };
	if (!context.of || signals != wanted)
	{
		if (context.of)
			LetGo(std::exchange(context, Context{}));
		ffxOverrideVersion version{};
		version.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
		version.versionId = denoiserId;
		ffxCreateBackendDX12Desc backend{};
		backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
		backend.header.pNext = &version.header;
		backend.device = device.Get();
		ffxCreateContextDescDenoiser d{};
		d.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_DENOISER;
		d.header.pNext = &backend.header;
		d.version = FFX_DENOISER_VERSION;
		d.maxRenderSize = { room.has.width, room.has.height };
		d.signalFlags = signals = wanted;
		const AsItIs graphicsCard(device.Get());
		if (const auto r = denoiser.create(&context.of, &d.header, nullptr); r != FFX_API_RETURN_OK)
		{
			context.of = nullptr;
			return said("ffxCreateContext", r);
		}
		stability = -1;
		reset = true;
		Log::Info("Ray reconstruction: {} at {}x{}, diffuse light {}, specular light {}", denoiserName, room.has.width, room.has.height,
			wanted & FFX_DENOISER_SIGNAL_INDIRECT_DIFFUSE ? "with its rays' lengths" : "without its rays' lengths",
			wanted & FFX_DENOISER_SIGNAL_INDIRECT_SPECULAR ? "with its rays' lengths" : "without its rays' lengths");
	}
	if (const int held = options.stability.load(std::memory_order_relaxed); held != stability && (held >= 0 || stability >= 0))
	{
		float value = static_cast<float>(std::clamp(held, 0, 100)) / 100.0f;
		if (held < 0)
		{
			ffxQueryDescDenoiserGetDefaultKeyValue q{};
			q.header.type = FFX_API_QUERY_DESC_TYPE_DENOISER_GET_DEFAULT_KEYVALUE;
			q.key = FFX_API_CONFIGURE_DENOISER_KEY_STABILITY_BIAS;
			q.count = 1u;
			q.data = &value;
			if (denoiser.query(&context.of, &q.header) != FFX_API_RETURN_OK)
				value = 1.0f;
		}
		ffxConfigureDescDenoiserKeyValue k{};
		k.header.type = FFX_API_CONFIGURE_DESC_TYPE_DENOISER_KEYVALUE;
		k.key = FFX_API_CONFIGURE_DENOISER_KEY_STABILITY_BIAS;
		k.count = 1u;
		k.data = &value;
		if (const auto r = denoiser.configure(&context.of, &k.header); r != FFX_API_RETURN_OK)
			Log::Warn("Ray reconstruction: the denoiser's stability can't be set ({})", r);
		stability = held;
	}

	const auto texture = [&](uint32_t which, uint32_t state) { return ffxApiGetResourceDX12(passes.texture[which].Get(), state); };
	constexpr uint32_t kRead = FFX_API_RESOURCE_STATE_COMPUTE_READ, kWrite = FFX_API_RESOURCE_STATE_UNORDERED_ACCESS;
	ffxDispatchDescDenoiser d{};
	d.header.type = FFX_API_DISPATCH_DESC_TYPE_DENOISER;
	d.commandList = list;
	d.linearDepth = texture(LinearDepth, kRead);
	d.motionVectors = texture(Moved, kRead);
	d.normals = texture(NormalRoughness, kRead);
	d.specularAlbedo = texture(SpecularColor, kRead);
	d.diffuseAlbedo = texture(DiffuseColor, kRead);
	d.motionVectorScale = { 1.0f, 1.0f, 1.0f };
	d.jitterOffsets = { jitter[0], jitter[1] };
	Matrix before = viewToWorld;
	if (!reset)
		(void)Invert(previousView, before);
	d.cameraPositionDelta = { static_cast<float>(before[12] - viewToWorld[12]), static_cast<float>(before[13] - viewToWorld[13]), static_cast<float>(before[14] - viewToWorld[14]) };
	static_assert(sizeof(d.view) == 16u * sizeof(float));
	float rows[2][16];
	for (size_t i = 0; i < 16u; ++i)
	{
		rows[0][i] = static_cast<float>(view[i]);
		rows[1][i] = static_cast<float>(viewToClip[i]);
	}
	std::memcpy(&d.view, rows[0], sizeof(d.view));
	std::memcpy(&d.projection, rows[1], sizeof(d.projection));
	d.linearDepthBounds = { 0.0f, c.depth[2] };
	d.renderSize = { w, h };
	d.frameIndex = static_cast<uint32_t>(pictures);
	d.flags = FFX_DENOISER_DISPATCH_NON_GAMMA_ALBEDO | (reset ? FFX_DENOISER_DISPATCH_RESET : 0u);

	// Every one of the four has a header and a signal, in this order
	ffxDispatchDescDenoiserDirectDiffuse diffuse{};
	diffuse.header.type = wanted & FFX_DENOISER_SIGNAL_INDIRECT_DIFFUSE ? FFX_API_DISPATCH_DESC_TYPE_DENOISER_INDIRECT_DIFFUSE : FFX_API_DISPATCH_DESC_TYPE_DENOISER_DIRECT_DIFFUSE;
	diffuse.signal = { texture(NoisyDiffuse, kRead), texture(CleanDiffuse, kWrite), 0u };
	ffxDispatchDescDenoiserDirectSpecular specular{};
	specular.header.type = wanted & FFX_DENOISER_SIGNAL_INDIRECT_SPECULAR ? FFX_API_DISPATCH_DESC_TYPE_DENOISER_INDIRECT_SPECULAR : FFX_API_DISPATCH_DESC_TYPE_DENOISER_DIRECT_SPECULAR;
	specular.signal = { texture(NoisySpecular, kRead), texture(CleanSpecular, kWrite), 0u };
	static_assert(sizeof(ffxDispatchDescDenoiserIndirectDiffuse) == sizeof(diffuse) && offsetof(ffxDispatchDescDenoiserIndirectDiffuse, signal) == offsetof(ffxDispatchDescDenoiserDirectDiffuse, signal) &&
		sizeof(ffxDispatchDescDenoiserIndirectSpecular) == sizeof(specular) && offsetof(ffxDispatchDescDenoiserIndirectSpecular, signal) == offsetof(ffxDispatchDescDenoiserDirectSpecular, signal));
	d.header.pNext = &diffuse.header;
	diffuse.header.pNext = &specular.header;
	const auto r = denoiser.dispatch(&context.of, &d.header);
	return r == FFX_API_RETURN_OK || said("ffxDispatch", r);
}

bool Feature::Upscale(ID3D12GraphicsCommandList* list, const NGXParameter& p, uint32_t w, uint32_t h, const Camera& camera, bool reset, std::string& why)
{
	constexpr uint32_t kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const auto ours = [&](uint32_t which) { return OptiFgTexture{ passes.texture[which].Get(), kRead, room.has.width, room.has.height }; };
	OptiUpscale u{};
	u.size = sizeof(u);
	u.commandList = list;
	u.color = ours(Composed);
	u.depth = ours(HardDepth);
	u.motion = ours(Moved);
	if (ID3D12Resource* const exposure = Resource(p, "ExposureTexture"); exposure && !(flags & 64u))
		u.exposure = { exposure, kRead, 1u, 1u };
	u.output = { Resource(p, "Output"), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, out.width, out.height };
	u.flags = (flags & 1u ? OptiUpscale_Hdr : 0u) | (flags & 8u ? OptiUpscale_InvertedDepth : 0u) | (u.exposure.resource ? 0u : OptiUpscale_AutoExposure) | (reset ? OptiUpscale_Reset : 0u);
	u.renderWidth = w;
	u.renderHeight = h;
	u.motionScaleX = static_cast<float>(w);
	u.motionScaleY = static_cast<float>(h);
	u.jitterX = jitter[0];
	u.jitterY = jitter[1];
	u.preExposure = Finite(p.GetOr<float>("DLSS.Pre.Exposure", 1.0f), 1.0f);
	u.cameraNear = camera.nearPlane;
	u.cameraFar = camera.farPlane;
	u.cameraVerticalFov = camera.verticalFov;
	const uint64_t ms = GetTickCount64();
	const float told = Finite(p.GetOr<float>("FrameTimeDeltaInMsec", 0.0f), 0.0f);
	u.frameTimeMs = told > 0.0f ? told : shown ? static_cast<float>((std::min)(ms - shown, uint64_t{ 200u })) : 16.7f;
	shown = ms;

	if (before[0] && (before[0] != w || before[1] != h))
		sizesChange = true;
	before[0] = w;
	before[1] = h;
	if (upscaler && !upscaler->Fits(u))
		LetGo(std::move(upscaler));
	if (!upscaler)
	{
		if (upscalerDll.empty() && (upscalerDll = UpscalerDll(why)).empty())
			return false;
		const AsItIs graphicsCard(device.Get());
		upscaler = xemfg_standalone::MakeFsr(device.Get(), u, upscalerDll, sizesChange, why);
		if (!upscaler)
			return false;
		Log::Info("Ray reconstruction: {} from {}x{} to {}x{}", upscaler->Name(), w, h, out.width, out.height);
	}
	return upscaler->Record(u, why) == OptiUpscaleResult_Evaluated;
}

bool Ready(ID3D12Device* device, uint64_t& id, std::string& name)
{
	std::string why;
	const AsItIs graphicsCard(device);
	if (EndedLast(kTriedDenoiser))
		why = kEndedLast;
	else if (denoiser.Load(why) && denoiser.Offers(device, id, name, why))
		return true;
	if (all.status.why != why)
		Log::Warn("Ray reconstruction: {}", why);
	all.status.why = why;
	return false;
}

struct Ours
{
	Passes::Shaders shaders;
	std::string why; // empty: they are there
};
// A driver that hasn't seen them yet takes a while with them: that is begun when the game asks for ray reconstruction, and it goes on in the meantime
void BeginOurs(ID3D12Device* device)
{
	if (all.oursOf.Get() == device)
		return;
	PinThisModule(); // the thread is in it
	all.ours = std::async(std::launch::async, [of = ComPtr<ID3D12Device>(device)]() -> std::shared_ptr<const Ours> {
		const uint64_t from = GetTickCount64();
		auto ours = std::make_shared<Ours>();
		if (ours->shaders.Make(of.Get(), ours->why))
			Log::Info("Ray reconstruction: its own shaders took the driver {} ms", GetTickCount64() - from);
		return ours;
	}).share();
	all.oursOf = device;
}

void CALLBACK TidyLater(PTP_CALLBACK_INSTANCE, void*, PTP_TIMER timer)
{
	{
		const std::lock_guard lock(all.mutex);
		Tidy();
	}
	CloseThreadpoolTimer(timer);
}

// ---- NGX ------------------------------------------------------------------------------------------------------------------------------------

constexpr uint32_t kRayReconstruction = 13u;

NGXResult InitExt(unsigned long long, const wchar_t*, ID3D12Device* device, uint32_t, const void*)
{
	if (!device)
		return NGX_FAIL_INVALID_PARAMETER;
	try
	{
		const std::lock_guard lock(all.mutex);
		uint64_t id = 0u;
		std::string name;
		if (!Ready(device, id, name))
			return NGX_FAIL_FEATURE_NOT_SUPPORTED;
		BeginOurs(device);
		return NGX_SUCCESS;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}
NGXResult CreateFeature(ID3D12GraphicsCommandList* list, uint32_t feature, NGXParameter* parameters, NGXHandle** handle)
{
	if (feature != kRayReconstruction)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;
	return list && parameters && handle ? stack_room::Do("ray reconstruction's start", [&] { return Create(list, *parameters, handle); }) : NGX_FAIL_INVALID_PARAMETER;
}
NGXResult EvaluateFeature(ID3D12GraphicsCommandList* list, const NGXHandle* handle, const NGXParameter* parameters, void*)
{
	return list && parameters && handle ? Evaluate(list, handle, *parameters) : NGX_FAIL_INVALID_PARAMETER;
}
NGXResult Shutdown()
{
	std::vector<NGXHandle*> left;
	{
		const std::lock_guard lock(all.mutex);
		for (const auto& f : all.features)
			left.push_back(f.get());
	}
	for (NGXHandle* const handle : left)
		(void)Release(handle);
	return NGX_SUCCESS;
}
NGXResult Shutdown1(ID3D12Device*) { return Shutdown(); }
} // namespace

NGXResult Create(ID3D12GraphicsCommandList* list, const NGXParameter& p, NGXHandle** handle)
{
	*handle = nullptr;
	try
	{
		const std::lock_guard lock(all.mutex);
		Tidy();
		auto made = std::make_unique<Feature>();
		const Said said = SizesOf(p);
		made->said = made->room.has = said.drawn;
		made->out = said.out;
		made->flags = p.GetOr<uint32_t>("DLSS.Feature.Create.Flags", 0u);
		made->hardwareDepth = p.GetOr<uint32_t>("DLSS.Use.HW.Depth", 0u);
		made->roughnessMode = p.GetOr<uint32_t>("DLSS.Roughness.Mode", 0u);
		if (!CanBe(said) ||
			FAILED(list->GetDevice(IID_PPV_ARGS(&made->device))))
			return NGX_FAIL_INVALID_PARAMETER;
		if (!Ready(made->device.Get(), made->denoiserId, made->denoiserName))
			return NGX_FAIL_FEATURE_NOT_SUPPORTED;
		Trying trying(kTriedDenoiser);
		BeginOurs(made->device.Get());
		const std::shared_ptr<const Ours> ours = all.ours.get();
		std::string why = ours->why;
		if (!why.empty())
			all.oursOf.Reset(); // the next one tries again
		if (!why.empty() || !made->passes.Make(made->device.Get(), ours->shaders, said.drawn.width, said.drawn.height, why))
		{
			Log::Error("Ray reconstruction: {}", why);
			all.status.why = why;
			return NGX_FAIL;
		}
		made->Id = AllocateSharedNGXHandleId();
		Log::Info("Ray reconstruction: {}x{} to {}x{}{}, flags 0x{:X}, {} depth", said.drawn.width, said.drawn.height, said.out.width, said.out.height, said.turned ? kTurned : "", made->flags,
			made->hardwareDepth ? "hardware" : "linear");
		all.status = {};
		*handle = made.get();
		all.features.push_back(std::move(made));
		trying.made = true;
		return NGX_SUCCESS;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}

NGXResult Evaluate(ID3D12GraphicsCommandList* list, const NGXHandle* handle, const NGXParameter& p)
{
	try
	{
		const std::lock_guard lock(all.mutex);
		Tidy();
		const auto it = std::find_if(all.features.begin(), all.features.end(), [&](const auto& f) { return f.get() == handle; });
		if (it == all.features.end())
			return NGX_FAIL_FEATURE_NOT_FOUND;
		Feature& f = **it;
		recording::EvaluateRayReconstruction(list, p, { f.said.width, f.said.height, f.out.width, f.out.height, f.flags, static_cast<int>(f.hardwareDepth), static_cast<int>(f.roughnessMode) });
		if (!std::exchange(f.told, true))
			Log::Info("Ray reconstruction: the game gives {}", Given(p, f.flags, static_cast<int>(f.hardwareDepth), static_cast<int>(f.roughnessMode)));
		const NGXResult r = f.Evaluate(list, p);
		if (r == NGX_SUCCESS)
			Trial().Ran(kTriedDenoiser);
		return r;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}

NGXResult Release(NGXHandle* handle)
{
	try
	{
		const std::lock_guard lock(all.mutex);
		const auto it = std::find_if(all.features.begin(), all.features.end(), [&](const auto& f) { return f.get() == handle; });
		if (it == all.features.end())
			return NGX_SUCCESS;
		LetGo(std::move(*it));
		all.features.erase(it);
		all.status = {};
		Trial().End();
		// Nothing may be asked of this any more, and it is much video memory
		PinThisModule();
		if (PTP_TIMER const timer = CreateThreadpoolTimer(&TidyLater, nullptr, nullptr))
		{
			ULARGE_INTEGER at;
			at.QuadPart = static_cast<ULONGLONG>(-static_cast<LONGLONG>((kStillInUse + 500u) * 10000u));
			FILETIME when{ at.LowPart, at.HighPart };
			SetThreadpoolTimer(timer, &when, 0u, 0u);
		}
		return NGX_SUCCESS;
	}
	catch (...)
	{
		return NGX_FAIL;
	}
}

void TryAgain() noexcept { Trial().Again(kTriedDenoiser); }

Status GetStatus()
{
	const std::lock_guard lock(all.mutex);
	return all.status;
}

void* GetProc(void*, const char* name) noexcept
{
	struct { const char* name; void* is; } const kAll[] = {
		{ "NVSDK_NGX_D3D12_Init_Ext", reinterpret_cast<void*>(&InitExt) },
		{ "NVSDK_NGX_D3D12_CreateFeature", reinterpret_cast<void*>(&CreateFeature) },
		{ "NVSDK_NGX_D3D12_EvaluateFeature", reinterpret_cast<void*>(&EvaluateFeature) },
		{ "NVSDK_NGX_D3D12_ReleaseFeature", reinterpret_cast<void*>(&Release) },
		{ "NVSDK_NGX_D3D12_Shutdown", reinterpret_cast<void*>(&Shutdown) },
		{ "NVSDK_NGX_D3D12_Shutdown1", reinterpret_cast<void*>(&Shutdown1) },
	};
	for (const auto& f : kAll)
		if (name && std::strcmp(f.name, name) == 0)
			return f.is;
	return nullptr;
}
} // namespace rr
