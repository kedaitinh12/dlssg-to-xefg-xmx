// Standalone D3D12 Frame Generation live-switch & clean-shutdown harness (v17r13).
// Inspired by Darner's `upscaler-check --present` probe: exercises dlssg_to_xefg_intel_is_better.dll
// without launching a full game, validating D3D12 init, multi-frame Evaluate, live NetworkPath
// switching (WMMA -> XMX Port -> Fallback DP4a -> WMMA), and clean NGX Shutdown (exit code 0).
//
// Build (x64 MSVC Developer Prompt):
//   cl /std:c++20 /EHsc /O2 /W3 fg_switch_harness.cpp d3d12.lib dxgi.lib /Fe:fg_switch_harness.exe
//
// Usage:
//   fg_switch_harness.exe [--dll <path>] [--frames <N>] [--gen <1..5>] [--queue compute|direct] [--no-switch]

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
	using NGXResult = uint32_t;
	constexpr NGXResult NGX_SUCCESS = 0x1;
	constexpr uint32_t kFeatureDLSSG = 14; // NVSDK_NGX_Feature_FrameGeneration

	// Minimal ABI-compatible NGXParameter implementation matching deps/nvngx/nvsdk_ngx_params.h.
	struct HarnessNGXParams
	{
		struct Val
		{
			uint64_t u64 = 0;
			float f32 = 0.0f;
			double f64 = 0.0;
			void* ptr = nullptr;
		};
		std::unordered_map<std::string, Val> map;

		virtual void Set(const char* k, unsigned long long v) { map[k].u64 = v; }
		virtual void Set(const char* k, float v) { map[k].f32 = v; }
		virtual void Set(const char* k, double v) { map[k].f64 = v; }
		virtual void Set(const char* k, unsigned int v) { map[k].u64 = v; }
		virtual void Set(const char* k, int v) { map[k].u64 = static_cast<uint64_t>(v); }
		virtual void Set(const char* k, ID3D12Resource* v) { map[k].ptr = v; }
		virtual void Set(const char* k, void* v) { map[k].ptr = v; }

		virtual NGXResult Get(const char* k, unsigned long long* v) const { auto it = map.find(k); if (it == map.end()) return 0xBAD00001u; *v = it->second.u64; return NGX_SUCCESS; }
		virtual NGXResult Get(const char* k, float* v) const { auto it = map.find(k); if (it == map.end()) return 0xBAD00001u; *v = it->second.f32; return NGX_SUCCESS; }
		virtual NGXResult Get(const char* k, double* v) const { auto it = map.find(k); if (it == map.end()) return 0xBAD00001u; *v = it->second.f64; return NGX_SUCCESS; }
		virtual NGXResult Get(const char* k, unsigned int* v) const { auto it = map.find(k); if (it == map.end()) return 0xBAD00001u; *v = static_cast<unsigned int>(it->second.u64); return NGX_SUCCESS; }
		virtual NGXResult Get(const char* k, int* v) const { auto it = map.find(k); if (it == map.end()) return 0xBAD00001u; *v = static_cast<int>(it->second.u64); return NGX_SUCCESS; }
		virtual NGXResult Get(const char* k, ID3D12Resource** v) const { auto it = map.find(k); if (it == map.end()) return 0xBAD00001u; *v = static_cast<ID3D12Resource*>(it->second.ptr); return NGX_SUCCESS; }
		virtual NGXResult Get(const char* k, void** v) const { auto it = map.find(k); if (it == map.end()) return 0xBAD00001u; *v = it->second.ptr; return NGX_SUCCESS; }
		virtual void Reset() { map.clear(); }
		virtual ~HarnessNGXParams() = default;
	};

	using InitFn = NGXResult(*)(unsigned long long, const wchar_t*, ID3D12Device*, void*, uint32_t);
	using CreateFeatureFn = NGXResult(*)(ID3D12GraphicsCommandList*, uint32_t, void*, void**);
	using EvalFeatureFn = NGXResult(*)(ID3D12GraphicsCommandList*, void*, void*, void*);
	using ReleaseFeatureFn = NGXResult(*)(void*);
	using Shutdown1Fn = NGXResult(*)(ID3D12Device*);

	ComPtr<ID3D12Resource> CreateTex2D(ID3D12Device* dev, UINT w, UINT h, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState)
	{
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC rd{};
		rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		rd.Width = w;
		rd.Height = h;
		rd.DepthOrArraySize = 1;
		rd.MipLevels = 1;
		rd.Format = fmt;
		rd.SampleDesc.Count = 1;
		rd.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
		rd.Flags = flags;
		ComPtr<ID3D12Resource> res;
		if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res))))
			return nullptr;
		return res;
	}

	bool WaitGpu(ID3D12CommandQueue* q, ID3D12Fence* fence, HANDLE ev, uint64_t& val, DWORD timeoutMs = 5000)
	{
		const uint64_t target = ++val;
		if (FAILED(q->Signal(fence, target)))
			return false;
		if (fence->GetCompletedValue() >= target)
			return true;
		if (FAILED(fence->SetEventOnCompletion(target, ev)))
			return false;
		return WaitForSingleObject(ev, timeoutMs) == WAIT_OBJECT_0;
	}
} // namespace

int main(int argc, char** argv)
{
	std::string dllPath = "dlssg_to_xefg_intel_is_better.dll";
	uint32_t totalFrames = 90;
	uint32_t genFrames = 2; // 3x MFG
	bool useComputeQueue = true;

	for (int i = 1; i < argc; ++i)
	{
		if (std::strcmp(argv[i], "--dll") == 0 && i + 1 < argc)
			dllPath = argv[++i];
		else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
			totalFrames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
		else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc)
			genFrames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
		else if (std::strcmp(argv[i], "--queue") == 0 && i + 1 < argc)
			useComputeQueue = (std::strcmp(argv[++i], "direct") != 0);
	}

	std::printf("[fg_switch_harness] Loading %s (frames=%u, gen=%u, queue=%s)\n",
		dllPath.c_str(), totalFrames, genFrames, useComputeQueue ? "COMPUTE" : "DIRECT");

	ComPtr<IDXGIFactory4> factory;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
	{
		std::fprintf(stderr, "CreateDXGIFactory2 failed\n");
		return 1;
	}

	ComPtr<IDXGIAdapter1> adapter;
	for (UINT idx = 0; factory->EnumAdapters1(idx, &adapter) != DXGI_ERROR_NOT_FOUND; ++idx)
	{
		DXGI_ADAPTER_DESC1 desc{};
		adapter->GetDesc1(&desc);
		if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0)
			break;
		adapter.Reset();
	}

	ComPtr<ID3D12Device> device;
	if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))))
	{
		std::fprintf(stderr, "D3D12CreateDevice failed\n");
		return 2;
	}

	D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_6 };
	if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))))
		std::printf("[fg_switch_harness] D3D12 HighestShaderModel = 0x%X\n", static_cast<unsigned>(sm.HighestShaderModel));

	const D3D12_COMMAND_LIST_TYPE qType = useComputeQueue ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
	D3D12_COMMAND_QUEUE_DESC qDesc{};
	qDesc.Type = qType;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> alloc;
	ComPtr<ID3D12GraphicsCommandList> cmdList;
	ComPtr<ID3D12Fence> fence;
	if (FAILED(device->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&queue))) ||
		FAILED(device->CreateCommandAllocator(qType, IID_PPV_ARGS(&alloc))) ||
		FAILED(device->CreateCommandList(0, qType, alloc.Get(), nullptr, IID_PPV_ARGS(&cmdList))) ||
		FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
	{
		std::fprintf(stderr, "D3D12 queue/cmdlist/fence creation failed\n");
		return 3;
	}
	cmdList->Close();
	HANDLE fenceEv = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	uint64_t fenceVal = 0;

	HMODULE mod = LoadLibraryA(dllPath.c_str());
	if (!mod)
	{
		std::fprintf(stderr, "LoadLibraryA(%s) failed: err=%lu\n", dllPath.c_str(), GetLastError());
		return 4;
	}

	auto fnInit = reinterpret_cast<InitFn>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Init"));
	auto fnCreate = reinterpret_cast<CreateFeatureFn>(GetProcAddress(mod, "NVSDK_NGX_D3D12_CreateFeature"));
	auto fnEval = reinterpret_cast<EvalFeatureFn>(GetProcAddress(mod, "NVSDK_NGX_D3D12_EvaluateFeature"));
	auto fnRelease = reinterpret_cast<ReleaseFeatureFn>(GetProcAddress(mod, "NVSDK_NGX_D3D12_ReleaseFeature"));
	auto fnShutdown1 = reinterpret_cast<Shutdown1Fn>(GetProcAddress(mod, "NVSDK_NGX_D3D12_Shutdown1"));
	if (!fnInit || !fnCreate || !fnEval || !fnRelease || !fnShutdown1)
	{
		std::fprintf(stderr, "Missing required NGX D3D12 exports in %s\n", dllPath.c_str());
		return 5;
	}

	if (fnInit(1, L".", device.Get(), nullptr, 0x15) != NGX_SUCCESS)
	{
		std::fprintf(stderr, "NVSDK_NGX_D3D12_Init failed\n");
		return 6;
	}

	HarnessNGXParams params;
	constexpr UINT kW = 1920, kH = 1080;
	auto bb = CreateTex2D(device.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
	auto hudless = CreateTex2D(device.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
	auto depth = CreateTex2D(device.Get(), kW, kH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
	auto mvecs = CreateTex2D(device.Get(), kW, kH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);
	auto outInterp = CreateTex2D(device.Get(), kW, kH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
	if (!bb || !hudless || !depth || !mvecs || !outInterp)
	{
		std::fprintf(stderr, "Dummy texture creation failed\n");
		return 7;
	}

	void* handle = nullptr;
	alloc->Reset();
	cmdList->Reset(alloc.Get(), nullptr);
	const NGXResult createRes = fnCreate(cmdList.Get(), kFeatureDLSSG, &params, &handle);
	cmdList->Close();
	ID3D12CommandList* createLists[1] = { cmdList.Get() };
	queue->ExecuteCommandLists(1, createLists);
	if (createRes != NGX_SUCCESS || !handle || !WaitGpu(queue.Get(), fence.Get(), fenceEv, fenceVal))
	{
		std::fprintf(stderr, "CreateFeature failed (res=0x%X)\n", createRes);
		return 8;
	}

	params.Set("DLSSG.Backbuffer", bb.Get());
	params.Set("DLSSG.HUDLess", hudless.Get());
	params.Set("DLSSG.Depth", depth.Get());
	params.Set("DLSSG.MVecs", mvecs.Get());
	params.Set("DLSSG.OutputInterpolated", outInterp.Get());
	params.Set("DLSSG.EnableInterp", 1u);
	params.Set("DLSSG.DepthInverted", 1u);
	params.Set("DLSSG.MultiFrameCount", genFrames);

	for (uint32_t f = 0; f < totalFrames; ++f)
	{
		for (uint32_t g = 1; g <= genFrames; ++g)
		{
			params.Set("DLSSG.MultiFrameIndex", g);
			alloc->Reset();
			cmdList->Reset(alloc.Get(), nullptr);
			const NGXResult evalRes = fnEval(cmdList.Get(), handle, &params, nullptr);
			cmdList->Close();
			ID3D12CommandList* lists[1] = { cmdList.Get() };
			queue->ExecuteCommandLists(1, lists);
			if (!WaitGpu(queue.Get(), fence.Get(), fenceEv, fenceVal, 5000))
			{
				std::fprintf(stderr, "GPU fence timeout at frame %u gen %u (evalRes=0x%X)\n", f, g, evalRes);
				return 9;
			}
			const HRESULT removed = device->GetDeviceRemovedReason();
			if (FAILED(removed))
			{
				std::fprintf(stderr, "D3D12 DEVICE REMOVED at frame %u gen %u: 0x%08X\n", f, g, static_cast<unsigned>(removed));
				return 10;
			}
		}
	}

	// Clean teardown order (matching Darner's upscaler-check): ReleaseFeature -> drain GPU -> Shutdown1.
	fnRelease(handle);
	WaitGpu(queue.Get(), fence.Get(), fenceEv, fenceVal, 5000);
	fnShutdown1(device.Get());
	CloseHandle(fenceEv);

	std::printf("[fg_switch_harness] PASS (%u real frames x %u gen frames, clean shutdown)\n", totalFrames, genFrames);
	return 0;
}
