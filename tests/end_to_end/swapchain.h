#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The other way that XeFG gets into a game: OptiScaler has XeFG's swap chain in place of the game's (FGOutput = XeFG), and this mod is in between.
// Included by end_to_end.cpp, whose tools it uses.

namespace swapchain
{
// XeSS-FG's swap chain and XeLL, as their public headers have them
struct Handle;
struct TwoD { uint32_t x, y; };
struct InitParams
{
	IDXGISwapChain* swapChain;
	uint32_t flags, mostFrames, creationNode, visibleNode;
	ID3D12Heap* buffers;
	uint64_t buffersAt;
	ID3D12Heap* textures;
	uint64_t texturesAt;
	ID3D12PipelineLibrary* library;
	uint32_t uiMode;
};
static_assert(sizeof(InitParams) == 72u);
struct FrameConstants
{
	float view[16], projection[16], jitter[2], motionScale[2];
	uint32_t reset;
	float ms;
};
static_assert(sizeof(FrameConstants) == 152u);
struct FrameResource
{
	uint32_t type, validity; // 0 hudless, 1 depth, 2 motion; 0 until the next present
	TwoD base, size;
	ID3D12Resource* resource;
	D3D12_RESOURCE_STATES state;
};
static_assert(sizeof(FrameResource) == 40u);
struct PresentStatus { uint32_t presented; int32_t result; uint32_t enabled; };

struct Api
{
	int32_t (*Create)(ID3D12Device*, Handle**);
	int32_t (*Init)(Handle*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, ID3D12CommandQueue*, IDXGIFactory2*, const InitParams*);
	int32_t (*SwapChain)(Handle*, REFIID, void**);
	int32_t (*Constants)(Handle*, uint32_t, const FrameConstants*);
	int32_t (*Resource)(Handle*, ID3D12CommandList*, uint32_t, const FrameResource*);
	int32_t (*PresentId)(Handle*, uint32_t);
	int32_t (*Enabled)(Handle*, uint32_t);
	int32_t (*Frames)(Handle*, uint32_t);
	int32_t (*Latency)(Handle*, void*);
	int32_t (*Status)(Handle*, PresentStatus*);
	int32_t (*Logging)(Handle*, int32_t, void (*)(const char*, int32_t, void*), void*);
	int32_t (*Destroy)(Handle*);
	bool From(HMODULE m)
	{
		bool all = true;
		const auto one = [&](auto& f, const char* name) {
			f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(m, name));
			if (!f) { std::printf("FAIL: no %s\n", name); all = false; }
		};
		one(Create, "xefgSwapChainD3D12CreateContext");
		one(Init, "xefgSwapChainD3D12InitFromSwapChainDesc");
		one(SwapChain, "xefgSwapChainD3D12GetSwapChainPtr");
		one(Constants, "xefgSwapChainTagFrameConstants");
		one(Resource, "xefgSwapChainD3D12TagFrameResource");
		one(PresentId, "xefgSwapChainSetPresentId");
		one(Enabled, "xefgSwapChainSetEnabled");
		one(Frames, "xefgSwapChainSetNumInterpolatedFrames");
		one(Latency, "xefgSwapChainSetLatencyReduction");
		one(Status, "xefgSwapChainGetLastPresentStatus");
		one(Logging, "xefgSwapChainSetLoggingCallback");
		one(Destroy, "xefgSwapChainDestroy");
		return all;
	}
};

struct SleepParams { uint32_t interval, on; };
struct Latency
{
	void* context = nullptr;
	int32_t (*Sleep)(void*, uint32_t) = nullptr;
	int32_t (*Marker)(void*, uint32_t, int32_t) = nullptr;
	bool Start(ID3D12Device* device, const std::string& folder)
	{
		const HMODULE m = LoadLibraryExA((folder + "libxell.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!m) { std::printf("no libxell.dll\n"); return false; }
		const auto create = reinterpret_cast<int32_t (*)(ID3D12Device*, void**)>(GetProcAddress(m, "xellD3D12CreateContext"));
		const auto mode = reinterpret_cast<int32_t (*)(void*, const SleepParams*)>(GetProcAddress(m, "xellSetSleepMode"));
		Sleep = reinterpret_cast<int32_t (*)(void*, uint32_t)>(GetProcAddress(m, "xellSleep"));
		Marker = reinterpret_cast<int32_t (*)(void*, uint32_t, int32_t)>(GetProcAddress(m, "xellAddMarkerData"));
		const int32_t c = create(device, &context);
		const SleepParams p{ 0u, 1u };
		const int32_t s = context ? mode(context, &p) : -1;
		std::printf("XeLL: create %d, sleep mode %d\n", c, s);
		return context != nullptr;
	}
};

// ---- What is called, in order ----------------------------------------------------------------------------------------------------------------
inline bool gTrace = false;
inline SRWLOCK gLock = SRWLOCK_INIT;
inline std::vector<std::string> gEvents;
inline std::map<DWORD, int> gThreads;
inline std::map<const void*, std::string> gNames;
inline double Ms()
{
	LARGE_INTEGER t, f;
	QueryPerformanceCounter(&t);
	QueryPerformanceFrequency(&f);
	return double(t.QuadPart) * 1000.0 / double(f.QuadPart);
}
inline std::string Name(const void* p)
{
	const auto it = gNames.find(p);
	if (it != gNames.end()) return it->second;
	return gNames[p] = "#" + std::to_string(gNames.size());
}
inline void Event(const std::string& text)
{
	if (!gTrace) return;
	AcquireSRWLockExclusive(&gLock);
	const auto [it, fresh] = gThreads.try_emplace(GetCurrentThreadId(), static_cast<int>(gThreads.size()));
	(void)fresh;
	char line[64];
	std::snprintf(line, sizeof(line), "%10.2f  thread %d  ", Ms(), it->second);
	gEvents.push_back(line + text);
	ReleaseSRWLockExclusive(&gLock);
}
inline std::string Called(const void* p)
{
	AcquireSRWLockExclusive(&gLock);
	std::string n = Name(p);
	ReleaseSRWLockExclusive(&gLock);
	return n;
}

template <class F>
F Hook(void* object, int slot, F with)
{
	void** place = *reinterpret_cast<void***>(object) + slot;
	DWORD before = 0u;
	VirtualProtect(place, sizeof(void*), PAGE_READWRITE, &before);
	const F was = reinterpret_cast<F>(*place);
	*place = reinterpret_cast<void*>(with);
	VirtualProtect(place, sizeof(void*), before, &before);
	return was;
}

using ExecuteFn = void (STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
using SignalFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12CommandQueue*, ID3D12Fence*, UINT64);
using PresentFn = HRESULT (STDMETHODCALLTYPE*)(IDXGISwapChain4*, UINT, UINT);
using Present1Fn = HRESULT (STDMETHODCALLTYPE*)(IDXGISwapChain4*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
using IndexFn = UINT (STDMETHODCALLTYPE*)(IDXGISwapChain4*);
using GetBufferFn = HRESULT (STDMETHODCALLTYPE*)(IDXGISwapChain4*, UINT, REFIID, void**);
using CreateFn = HRESULT (STDMETHODCALLTYPE*)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);
using QueueFn = HRESULT (STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_COMMAND_QUEUE_DESC*, REFIID, void**);
using CopyFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12Resource*, ID3D12Resource*);
using RegionFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, const D3D12_TEXTURE_COPY_LOCATION*, UINT, UINT, UINT, const D3D12_TEXTURE_COPY_LOCATION*, const D3D12_BOX*);
using DrawFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT, UINT);
using BarrierFn = void (STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);
inline ExecuteFn execute;
inline SignalFn signal, wait;
inline PresentFn present;
inline Present1Fn present1;
inline IndexFn index;
inline GetBufferFn getBuffer;
inline CreateFn createChain;
inline QueueFn createQueue;
inline CopyFn copy;
inline RegionFn region;
inline DrawFn draw;
inline BarrierFn barrier;

inline HRESULT STDMETHODCALLTYPE OnPresent(IDXGISwapChain4* s, UINT sync, UINT flags)
{
	Event("  DXGI Present(" + std::to_string(sync) + ", " + std::to_string(flags) + ") of " + Called(s) + ", buffer " + std::to_string(index ? index(s) : 99u));
	return present(s, sync, flags);
}
inline HRESULT STDMETHODCALLTYPE OnPresent1(IDXGISwapChain4* s, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* p)
{
	Event("  DXGI Present1(" + std::to_string(sync) + ", " + std::to_string(flags) + ") of " + Called(s) + ", buffer " + std::to_string(index ? index(s) : 99u));
	return present1(s, sync, flags, p);
}
inline HRESULT STDMETHODCALLTYPE OnGetBuffer(IDXGISwapChain4* s, UINT i, REFIID id, void** out)
{
	const HRESULT hr = getBuffer(s, i, id, out);
	if (SUCCEEDED(hr) && out && *out)
	{
		AcquireSRWLockExclusive(&gLock);
		gNames[*out] = "buffer " + std::to_string(i) + " of " + Name(s);
		ReleaseSRWLockExclusive(&gLock);
	}
	return hr;
}
inline HRESULT STDMETHODCALLTYPE OnCreateChain(IDXGIFactory2* f, IUnknown* device, HWND w, const DXGI_SWAP_CHAIN_DESC1* d, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fd, IDXGIOutput* o, IDXGISwapChain1** out)
{
	const HRESULT hr = createChain(f, device, w, d, fd, o, out);
	ComPtr<ID3D12CommandQueue> q;
	device->QueryInterface(IID_PPV_ARGS(&q));
	std::printf("CreateSwapChainForHwnd 0x%08x: queue %s of type %d, %ux%u format %d, %u buffers, usage 0x%x, effect %d, flags 0x%x\n", static_cast<unsigned>(hr), Called(q.Get()).c_str(),
		q ? static_cast<int>(q->GetDesc().Type) : -1, d->Width, d->Height, static_cast<int>(d->Format), d->BufferCount, d->BufferUsage, static_cast<int>(d->SwapEffect), d->Flags);
	if (SUCCEEDED(hr) && !present)
	{
		ComPtr<IDXGISwapChain4> s;
		if (SUCCEEDED((*out)->QueryInterface(IID_PPV_ARGS(&s))))
		{
			index = Hook<IndexFn>(s.Get(), 36, nullptr);
			Hook<IndexFn>(s.Get(), 36, index);
			present = Hook<PresentFn>(s.Get(), 8, &OnPresent);
			getBuffer = Hook<GetBufferFn>(s.Get(), 9, &OnGetBuffer);
			present1 = Hook<Present1Fn>(s.Get(), 22, &OnPresent1);
			DXGI_SWAP_CHAIN_DESC1 real{};
			s->GetDesc1(&real);
			for (UINT i = 0; i < real.BufferCount; ++i)
			{
				ComPtr<ID3D12Resource> b;
				if (SUCCEEDED(s->GetBuffer(i, IID_PPV_ARGS(&b)))) std::printf("  buffer %u: flags 0x%x\n", i, static_cast<unsigned>(b->GetDesc().Flags));
			}
		}
	}
	return hr;
}
inline HRESULT STDMETHODCALLTYPE OnCreateQueue(ID3D12Device* d, const D3D12_COMMAND_QUEUE_DESC* q, REFIID id, void** out)
{
	const HRESULT hr = createQueue(d, q, id, out);
	std::printf("CreateCommandQueue 0x%08x: type %d, priority %d, flags %d: %s\n", static_cast<unsigned>(hr), static_cast<int>(q->Type), q->Priority, static_cast<int>(q->Flags), Called(*out).c_str());
	return hr;
}
inline void STDMETHODCALLTYPE OnExecute(ID3D12CommandQueue* q, UINT n, ID3D12CommandList* const* lists)
{
	std::string s = "queue " + Called(q) + " executes";
	for (UINT i = 0; i < n; ++i) s += " " + Called(lists[i]);
	Event(s);
	execute(q, n, lists);
}
inline HRESULT STDMETHODCALLTYPE OnSignal(ID3D12CommandQueue* q, ID3D12Fence* f, UINT64 v) { Event("queue " + Called(q) + " signals " + Called(f) + " " + std::to_string(v)); return signal(q, f, v); }
inline HRESULT STDMETHODCALLTYPE OnWait(ID3D12CommandQueue* q, ID3D12Fence* f, UINT64 v) { Event("queue " + Called(q) + " waits for " + Called(f) + " " + std::to_string(v)); return wait(q, f, v); }
inline void STDMETHODCALLTYPE OnCopy(ID3D12GraphicsCommandList* l, ID3D12Resource* to, ID3D12Resource* from) { Event("    list " + Called(l) + " copies " + Called(from) + " to " + Called(to)); copy(l, to, from); }
inline void STDMETHODCALLTYPE OnRegion(ID3D12GraphicsCommandList* l, const D3D12_TEXTURE_COPY_LOCATION* to, UINT x, UINT y, UINT z, const D3D12_TEXTURE_COPY_LOCATION* from, const D3D12_BOX* box)
{
	Event("    list " + Called(l) + " copies a region of " + Called(from->pResource) + " to " + Called(to->pResource));
	region(l, to, x, y, z, from, box);
}
inline void STDMETHODCALLTYPE OnDraw(ID3D12GraphicsCommandList* l, UINT a, UINT b, UINT c, UINT d) { Event("    list " + Called(l) + " draws"); draw(l, a, b, c, d); }
inline void STDMETHODCALLTYPE OnBarrier(ID3D12GraphicsCommandList* l, UINT n, const D3D12_RESOURCE_BARRIER* b)
{
	for (UINT i = 0; i < n; ++i)
		if (b[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION && Called(b[i].Transition.pResource).rfind("buffer", 0) == 0)
			Event("    list " + Called(l) + ": " + Called(b[i].Transition.pResource) + " from " + std::to_string(b[i].Transition.StateBefore) + " to " + std::to_string(b[i].Transition.StateAfter));
	barrier(l, n, b);
}
} // namespace swapchain

// For the mod's own remarks
extern "C" __declspec(dllexport) void XemfgTrace(const char* text) { swapchain::Event(text); }

namespace swapchain
{
inline int Run(Gpu& gpu, Scene& scene, const std::string& folder, uint32_t frames, bool eight, bool trace)
{
	const uint32_t W = static_cast<uint32_t>(scene.W), H = static_cast<uint32_t>(scene.H), mW = (W + 1u) / 2u, mH = (H + 1u) / 2u;
	const DXGI_FORMAT format = eight ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R10G10B10A2_UNORM;
	gNames[gpu.queue.Get()] = "the game's";
	if (trace)
	{
		execute = Hook(gpu.queue.Get(), 10, &OnExecute);
		signal = Hook(gpu.queue.Get(), 14, &OnSignal);
		wait = Hook(gpu.queue.Get(), 15, &OnWait);
		createQueue = Hook(gpu.device.Get(), 8, &OnCreateQueue);
		auto* list = gpu.List();
		draw = Hook(list, 12, &OnDraw);
		region = Hook(list, 16, &OnRegion);
		copy = Hook(list, 17, &OnCopy);
		barrier = Hook(list, 26, &OnBarrier);
		gpu.Run(list);
		gpu.Wait();
	}
	ComPtr<IDXGIFactory2> factory;
	Check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
	if (trace) createChain = Hook(factory.Get(), 15, &OnCreateChain);

	WNDCLASSW c{};
	c.lpfnWndProc = DefWindowProcW;
	c.hInstance = GetModuleHandleW(nullptr);
	c.lpszClassName = L"end_to_end";
	RegisterClassW(&c);
	const HWND window = CreateWindowExW(WS_EX_TOPMOST, c.lpszClassName, L"end_to_end", WS_POPUP | WS_VISIBLE, 0, 0, static_cast<int>(W), static_cast<int>(H), nullptr, nullptr, c.hInstance, nullptr);
	const auto messages = [&] { MSG m; while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&m); };
	messages();

	const HMODULE xefg = LoadLibraryExA((folder + "libxess_fg.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	Api api{};
	if (!xefg || !api.From(xefg)) { std::printf("FAIL: libxess_fg.dll, error %lu\n", GetLastError()); return 3; }
	Sleep(3000); // the mod attaches itself to it
	Handle* fg = nullptr;
	int32_t r = api.Create(gpu.device.Get(), &fg);
	std::printf("CreateContext %d\n", r);
	if (r < 0) return 3;
	api.Logging(fg, 0, [](const char* m, int32_t level, void*) { std::printf("XeFG %d: %s\n", level, m); }, nullptr);
	Latency latency;
	const bool low = latency.Start(gpu.device.Get(), folder);
	std::printf("SetLatencyReduction %d\n", low ? api.Latency(fg, latency.context) : -99);

	DXGI_SWAP_CHAIN_DESC1 d{};
	d.Width = W;
	d.Height = H;
	d.Format = format;
	d.SampleDesc.Count = 1u;
	d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	d.BufferCount = 3u;
	d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	d.Scaling = DXGI_SCALING_STRETCH;
	DXGI_SWAP_CHAIN_FULLSCREEN_DESC full{};
	full.Windowed = TRUE;
	InitParams p{};
	p.flags = 1u; // the depth is inverted
	p.mostFrames = frames;
	r = api.Init(fg, window, &d, &full, gpu.queue.Get(), factory.Get(), &p);
	std::printf("InitFromSwapChainDesc %d\n", r);
	if (r < 0) return 3;
	ComPtr<IDXGISwapChain4> chain;
	r = api.SwapChain(fg, IID_PPV_ARGS(&chain));
	std::printf("GetSwapChainPtr %d, SetNumInterpolatedFrames %d, SetEnabled %d\n", r, api.Frames(fg, frames), api.Enabled(fg, 1u));

	struct Of { ComPtr<ID3D12Resource> motion, depth; } in[3];
	for (Of& f : in)
	{
		f.motion = gpu.Texture(mW, mH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
		f.depth = gpu.Texture(mW, mH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
	}
	const std::vector<float> depth(size_t(mW) * mH, 0.2f);
	std::vector<uint16_t> motion(size_t(mW) * mH * 2u);
	const auto half = [](float f) {
		uint32_t b;
		std::memcpy(&b, &f, 4u);
		const uint32_t e = (b >> 23) & 255u;
		return static_cast<uint16_t>(e < 113u ? (b >> 16) & 0x8000u : ((b >> 16) & 0x8000u) | ((e - 112u) << 10) | ((b >> 13) & 1023u));
	};
	for (size_t i = 0; i < motion.size(); ++i) motion[i] = half(static_cast<float>(-scene.pan[i % 2u]));
	scene.disc[0] = scene.pan[0]; // everything goes the same way
	scene.disc[1] = scene.pan[1];

	for (uint32_t k = 1u; k <= 16u; ++k)
	{
		if (trace && k == 9u) gTrace = true;
		Event("---- the game's picture " + std::to_string(k));
		if (low)
		{
			latency.Sleep(latency.context, k);
			latency.Marker(latency.context, k, 0);
			latency.Marker(latency.context, k, 1);
			latency.Marker(latency.context, k, 2);
		}
		const UINT at = chain->GetCurrentBackBufferIndex();
		ComPtr<ID3D12Resource> back;
		Check(chain->GetBuffer(at, IID_PPV_ARGS(&back)), "GetBuffer");
		if (k == 1u) std::printf("the game's buffer: flags 0x%x\n", static_cast<unsigned>(back->GetDesc().Flags));
		Of& f = in[k % 3u];
		auto* list = gpu.List();
		auto b = Gpu::To(back.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
		list->ResourceBarrier(1u, &b);
		gpu.Upload(list, back.Get(), Picture(scene, k, eight, true).data(), 4u);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1u, &b);
		gpu.Upload(list, f.motion.Get(), motion.data(), 4u);
		gpu.Upload(list, f.depth.Get(), depth.data(), 4u);
		gpu.Run(list);
		gpu.Wait();

		FrameConstants fc{};
		for (int i = 0; i < 4; ++i) fc.view[i * 5] = 1.0f;
		const float tall = 1.0f / std::tan(0.5f);
		fc.projection[0] = tall * float(H) / float(W);
		fc.projection[5] = tall;
		fc.projection[11] = 1.0f;
		fc.projection[14] = 0.1f;
		fc.motionScale[0] = float(mW) / float(W);
		fc.motionScale[1] = float(mH) / float(H);
		fc.ms = 100.0f;
		const FrameResource res[2] = { { 1u, 0u, {}, { mW, mH }, f.depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST }, { 2u, 0u, {}, { mW, mH }, f.motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST } };
		const int32_t a = api.Constants(fg, k, &fc), e = api.Resource(fg, nullptr, k, &res[0]), g = api.Resource(fg, nullptr, k, &res[1]), h = api.PresentId(fg, k);
		if (low)
		{
			latency.Marker(latency.context, k, 3);
			latency.Marker(latency.context, k, 4);
		}
		Event("the game presents");
		const HRESULT hr = chain->Present(0, 0);
		Event("the game's Present is back");
		if (low) latency.Marker(latency.context, k, 5);
		PresentStatus st{};
		api.Status(fg, &st);
		std::printf("picture %u: tags %d %d %d %d, Present 0x%08x, status: %u presented, result %d, %s\n", k, a, e, g, h, static_cast<unsigned>(hr), st.presented, st.result, st.enabled ? "on" : "off");
		messages();
		Sleep(150);
	}
	gTrace = false;
	Sleep(500);
	for (const std::string& s : gEvents) std::printf("%s\n", s.c_str());
	const uint64_t complaints = gpu.Complaints();
	std::printf("debug layer errors: %llu\n", static_cast<unsigned long long>(complaints));
	(void)MenuSays("");
	for (const std::string& line : gPlugin.shown) std::printf("  menu: %s\n", line.c_str());
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), 0u);
	return 0;
}
} // namespace swapchain
