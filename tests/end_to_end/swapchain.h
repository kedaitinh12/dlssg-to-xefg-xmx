#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The other way that XeFG gets into a game: OptiScaler has XeFG's swap chain in the place of the game's (FGOutput = XeFG), and this mod is between
// the two. Here it is made and fed as OptiScaler does it, and what comes to be shown is read where it goes to Windows. Included by end_to_end.cpp.
//
// The game is one that is looked around in with the mouse (../standalone/look_hand.h), for Frame Warp behind XeFG's output.

#include "../standalone/look_hand.h"

#include <atomic>
#include <memory>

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
	uint32_t type, validity; // 0 without the interface, 1 depth, 2 motion; 0: until the next Present
	TwoD base, size;
	ID3D12Resource* resource;
	D3D12_RESOURCE_STATES state;
};
static_assert(sizeof(FrameResource) == 40u);
struct SleepParams { uint32_t interval, on; };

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
	int32_t (*Destroy)(Handle*);
	int32_t (*LatencyCreate)(ID3D12Device*, void**);
	int32_t (*LatencyMode)(void*, const SleepParams*);
	int32_t (*LatencySleep)(void*, uint32_t);
	int32_t (*LatencyMarker)(void*, uint32_t, int32_t);
	int32_t (*LatencyDestroy)(void*);
	bool From(HMODULE fg, HMODULE ll)
	{
		bool all = true;
		const auto one = [&](HMODULE m, auto& f, const char* name) {
			f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(m ? GetProcAddress(m, name) : nullptr);
			if (!f) { std::printf("FAIL: no %s\n", name); all = false; }
		};
		one(fg, Create, "xefgSwapChainD3D12CreateContext");
		one(fg, Init, "xefgSwapChainD3D12InitFromSwapChainDesc");
		one(fg, SwapChain, "xefgSwapChainD3D12GetSwapChainPtr");
		one(fg, Constants, "xefgSwapChainTagFrameConstants");
		one(fg, Resource, "xefgSwapChainD3D12TagFrameResource");
		one(fg, PresentId, "xefgSwapChainSetPresentId");
		one(fg, Enabled, "xefgSwapChainSetEnabled");
		one(fg, Frames, "xefgSwapChainSetNumInterpolatedFrames");
		one(fg, Latency, "xefgSwapChainSetLatencyReduction");
		one(fg, Destroy, "xefgSwapChainDestroy");
		one(ll, LatencyCreate, "xellD3D12CreateContext");
		one(ll, LatencyMode, "xellSetSleepMode");
		one(ll, LatencySleep, "xellSleep");
		one(ll, LatencyMarker, "xellAddMarkerData");
		one(ll, LatencyDestroy, "xellDestroyContext");
		return all;
	}
};

inline void Call(int32_t r, const char* what)
{
	if (r >= 0) return;
	std::printf("FAIL: %s: %d\n", what, r);
	std::exit(3);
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

// What is shown: XeFG's own swap chain, which the game never sees, and a copy of each picture that it hands to Windows
class Shown
{
public:
	struct Picture
	{
		double at;
		uint32_t number; // of all that were shown
		ComPtr<ID3D12Resource> pixels;
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT rows;
	};
	static inline std::vector<Picture> all;
	static inline std::atomic<uint32_t> count{ 0u };
	static inline std::atomic<bool> keep{ false };

	static void Watch(IDXGIFactory2* factory) { create = Hook(factory, 15, &OnCreate); }

private:
	using CreateFn = HRESULT (STDMETHODCALLTYPE*)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**);
	using Present1Fn = HRESULT (STDMETHODCALLTYPE*)(IDXGISwapChain4*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);
	static HRESULT STDMETHODCALLTYPE OnCreate(IDXGIFactory2* f, IUnknown* on, HWND w, const DXGI_SWAP_CHAIN_DESC1* d, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* full, IDXGIOutput* o, IDXGISwapChain1** out)
	{
		const HRESULT hr = create(f, on, w, d, full, o, out);
		std::printf("XeFG's swap chain: 0x%08x\n", static_cast<unsigned>(hr));
		if (FAILED(hr)) return hr;
		on->QueryInterface(IID_PPV_ARGS(queue.ReleaseAndGetAddressOf()));
		if (!present)
		{
			ComPtr<IDXGISwapChain4> four;
			Check((*out)->QueryInterface(IID_PPV_ARGS(&four)), "IDXGISwapChain4");
			present = Hook(four.Get(), 22, &OnPresent);
		}
		return hr;
	}
	static HRESULT STDMETHODCALLTYPE OnPresent(IDXGISwapChain4* chain, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* p)
	{
		const uint32_t number = count++;
		if (keep)
		{
			ComPtr<ID3D12Resource> buffer;
			ComPtr<ID3D12Device> device;
			Check(chain->GetBuffer(chain->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&buffer)), "XeFG's buffer");
			Check(queue->GetDevice(IID_PPV_ARGS(&device)), "XeFG's device");
			const D3D12_RESOURCE_DESC d = buffer->GetDesc();
			Picture picture{ LookNow(), number, {}, {} };
			uint64_t bytes = 0u;
			device->GetCopyableFootprints(&d, 0u, 1u, 0u, &picture.rows, nullptr, nullptr, &bytes);
			const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
			D3D12_RESOURCE_DESC b{};
			b.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
			b.Width = bytes;
			b.Height = b.DepthOrArraySize = b.MipLevels = 1u;
			b.SampleDesc.Count = 1u;
			b.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
			Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&picture.pixels)), "a buffer");
			allocators.emplace_back();
			lists.emplace_back();
			const D3D12_COMMAND_LIST_TYPE type = queue->GetDesc().Type;
			Check(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocators.back())), "CreateCommandAllocator");
			Check(device->CreateCommandList(0u, type, allocators.back().Get(), nullptr, IID_PPV_ARGS(&lists.back())), "CreateCommandList");
			auto* list = lists.back().Get();
			auto t = Gpu::To(buffer.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
			list->ResourceBarrier(1u, &t);
			D3D12_TEXTURE_COPY_LOCATION from{ buffer.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, to{ picture.pixels.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
			to.PlacedFootprint = picture.rows;
			list->CopyTextureRegion(&to, 0u, 0u, 0u, &from, nullptr);
			std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
			list->ResourceBarrier(1u, &t);
			Check(list->Close(), "the list's Close");
			ID3D12CommandList* one[] = { list };
			queue->ExecuteCommandLists(1u, one);
			all.push_back(std::move(picture)); // one after the other: XeFG shows nothing while it shows something
		}
		return present(chain, sync, flags, p);
	}
	static inline CreateFn create = nullptr;
	static inline Present1Fn present = nullptr;
	static inline ComPtr<ID3D12CommandQueue> queue;
	static inline std::vector<ComPtr<ID3D12CommandAllocator>> allocators;
	static inline std::vector<ComPtr<ID3D12GraphicsCommandList>> lists;
};

class Game
{
public:
	uint32_t W, H, frames;
	bool eight, hudless;
	double period = 100.0; // ms from one picture to the next
	std::unique_ptr<Hand> hand;
	struct Picture { double at, yaw; };
	std::vector<Picture> pictures; // that the game showed
	HWND window = nullptr;

	Game(Gpu& g, const std::string& folder, uint32_t w, uint32_t h, uint32_t n, bool bits8, bool withHudless) : W(w), H(h), frames(n), eight(bits8), hudless(withHudless), gpu(g)
	{
		Check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
		Shown::Watch(factory.Get());
		WNDCLASSW c{};
		c.lpfnWndProc = DefWindowProcW;
		c.hInstance = GetModuleHandleW(nullptr);
		c.lpszClassName = L"end_to_end";
		RegisterClassW(&c);
		window = CreateWindowExW(WS_EX_TOPMOST, c.lpszClassName, L"end_to_end", WS_POPUP | WS_VISIBLE, 0, 0, static_cast<int>(W), static_cast<int>(H), nullptr, nullptr, c.hInstance, nullptr);
		Messages();
		const HMODULE fg = LoadLibraryExA((folder + "libxess_fg.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH), ll = LoadLibraryExA((folder + "libxell.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
		if (!api.From(fg, ll)) std::exit(3);
		Sleep(3000); // the mod gets in between
		Call(api.LatencyCreate(gpu.device.Get(), &latency), "xellD3D12CreateContext");
		const SleepParams on{ 0u, 1u };
		Call(api.LatencyMode(latency, &on), "xellSetSleepMode");
		for (Inputs& f : in) f = {};
	}

	void Start()
	{
		Call(api.Create(gpu.device.Get(), &fg), "xefgSwapChainD3D12CreateContext");
		Call(api.Latency(fg, latency), "xefgSwapChainSetLatencyReduction");
		DXGI_SWAP_CHAIN_DESC1 d{};
		d.Width = W;
		d.Height = H;
		d.Format = eight ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R10G10B10A2_UNORM;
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
		Call(api.Init(fg, window, &d, &full, gpu.queue.Get(), factory.Get(), &p), "xefgSwapChainD3D12InitFromSwapChainDesc");
		Call(api.SwapChain(fg, IID_PPV_ARGS(&chain)), "xefgSwapChainD3D12GetSwapChainPtr");
		Make(making);
		Call(api.Enabled(fg, 1u), "xefgSwapChainSetEnabled");
	}
	void Make(uint32_t n) // frames between two pictures, from the next one on
	{
		making = n;
		Call(api.Frames(fg, n), "xefgSwapChainSetNumInterpolatedFrames");
	}
	void Stop()
	{
		gpu.Wait();
		chain.Reset();
		Call(api.Destroy(fg), "xefgSwapChainDestroy");
		fg = nullptr;
	}
	void Resize(uint32_t w, uint32_t h)
	{
		gpu.Wait();
		W = w;
		H = h;
		SetWindowPos(window, nullptr, 0, 0, static_cast<int>(w), static_cast<int>(h), SWP_NOZORDER | SWP_NOMOVE);
		Messages();
		Check(chain->ResizeBuffers(0u, w, h, DXGI_FORMAT_UNKNOWN, 0u), "ResizeBuffers");
		lastYaw = 1e9;
		for (Inputs& f : in) f = {};
	}

	void Play(int n)
	{
		for (int i = 0; i < n; ++i) Frame();
	}

private:
	void Messages()
	{
		MSG m;
		while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&m);
	}
	void Frame()
	{
		++id;
		const uint32_t mW = (W + 1u) / 2u, mH = (H + 1u) / 2u;
		const DXGI_FORMAT format = eight ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R10G10B10A2_UNORM;
		Inputs& f = in[id % 3u];
		if (!f.motion)
		{
			f.motion = gpu.Texture(mW, mH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
			f.depth = gpu.Texture(mW, mH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
			f.hudless = gpu.Texture(W, H, format, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
		}
		for (int32_t mark = 0; mark < 3; ++mark)
		{
			if (mark == 0) api.LatencySleep(latency, id);
			api.LatencyMarker(latency, id, mark);
		}
		// It comes to be shown a period after the one before it, and has the mouse of a while earlier in it
		const double at = (std::max)(lastAt + period, LookNow() + 25.0);
		while (LookNow() < at - 25.0) { Messages(); Sleep(1); }
		const double yaw = hand ? hand->At(at - kLookAge) * kLookPerCount : 0.0;

		std::vector<uint32_t> scene(size_t(W) * H), all;
		const double focal = LookFocal(H);
		if (across.size() != W || up.size() != scene.size())
		{
			across.resize(W);
			up.resize(scene.size());
			for (uint32_t x = 0; x < W; ++x)
			{
				const double px = x + 0.5 - W * 0.5;
				across[x] = std::atan(px / focal);
				for (uint32_t y = 0; y < H; ++y) up[size_t(y) * W + x] = ((y + 0.5 - H * 0.5) / std::hypot(px, focal) + 8.0) * focal / 8.0;
			}
		}
		const auto color = [&](float v) {
			const float rgb[3] = { (16.0f + 224.0f * v) / 255.0f, (32.0f + 192.0f * v) / 255.0f, (64.0f + 128.0f * v) / 255.0f };
			return Pack(rgb, eight);
		};
		for (uint32_t y = 0; y < H; ++y)
			for (uint32_t x = 0; x < W; ++x) scene[size_t(y) * W + x] = color(LookPattern((across[x] + yaw + 40.0) * focal / 8.0, up[size_t(y) * W + x]));
		all = scene;
		for (int y = static_cast<int>(kLookPanel[1]); y < static_cast<int>(kLookPanel[3]); ++y)
			for (int x = static_cast<int>(kLookPanel[0]); x < static_cast<int>(kLookPanel[2]); ++x) all[size_t(y) * W + x] = color(LookPattern((x + 0.5) / 5.0, (y + 0.5) / 5.0));

		// To where it was in the picture before. As in games, the interface has the motion of what is behind it
		const auto half = [](float v) {
			uint32_t b;
			std::memcpy(&b, &v, 4u);
			const uint32_t e = (b >> 23) & 255u;
			return static_cast<uint16_t>(e < 113u ? (b >> 16) & 0x8000u : ((b >> 16) & 0x8000u) | ((e - 112u) << 10) | ((b >> 13) & 1023u));
		};
		const bool restart = lastYaw > 1e8;
		const double turn = restart ? 0.0 : yaw - lastYaw;
		std::vector<uint16_t> motion(size_t(mW) * mH * 2u);
		for (uint32_t x = 0; x < mW; ++x)
		{
			const double px = (x + 0.5) * W / mW - W * 0.5, was = focal * std::tan(std::atan(px / focal) + turn), taller = std::hypot(was, focal) / std::hypot(px, focal);
			for (uint32_t y = 0; y < mH; ++y)
			{
				const double py = (y + 0.5) * H / mH - H * 0.5;
				motion[(size_t(y) * mW + x) * 2u] = half(static_cast<float>(was - px));
				motion[(size_t(y) * mW + x) * 2u + 1u] = half(static_cast<float>(py * (taller - 1.0)));
			}
		}
		const std::vector<float> depth(size_t(mW) * mH, 0.2f);
		const UINT buffer = chain->GetCurrentBackBufferIndex();
		ComPtr<ID3D12Resource> back;
		Check(chain->GetBuffer(buffer, IID_PPV_ARGS(&back)), "the game's buffer");
		if (id % 3u == 0u) gpu.Wait(); // XeFG lets the game get only so far ahead
		auto* list = gpu.List();
		auto b = Gpu::To(back.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
		list->ResourceBarrier(1u, &b);
		gpu.Upload(list, back.Get(), all.data(), 4u);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1u, &b);
		gpu.Upload(list, f.motion.Get(), motion.data(), 4u);
		gpu.Upload(list, f.depth.Get(), depth.data(), 4u);
		if (hudless) gpu.Upload(list, f.hudless.Get(), scene.data(), 4u);
		gpu.Run(list);

		FrameConstants c{};
		const float axes[3][3] = { { static_cast<float>(std::cos(yaw)), 0.0f, static_cast<float>(-std::sin(yaw)) }, { 0.0f, 1.0f, 0.0f }, { static_cast<float>(std::sin(yaw)), 0.0f, static_cast<float>(std::cos(yaw)) } };
		for (int i = 0; camera && i < 9; ++i) c.view[(i % 3) * 4 + i / 3] = axes[i / 3][i % 3];
		c.view[15] = camera ? 1.0f : 0.0f;
		const float tall = 1.0f / std::tan(1.03f * 0.5f);
		c.projection[0] = tall * static_cast<float>(H) / static_cast<float>(W);
		c.projection[5] = tall;
		c.projection[11] = 1.0f;
		c.projection[14] = 0.1f;
		c.motionScale[0] = static_cast<float>(mW) / static_cast<float>(W);
		c.motionScale[1] = static_cast<float>(mH) / static_cast<float>(H);
		c.reset = restart ? 1u : 0u;
		c.ms = static_cast<float>(lastAt > 0.0 ? at - lastAt : period);
		Call(api.Constants(fg, id, &c), "xefgSwapChainTagFrameConstants");
		const FrameResource given[3] = { { 1u, 0u, {}, { mW, mH }, f.depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST }, { 2u, 0u, {}, { mW, mH }, f.motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST },
			{ 0u, 0u, {}, { W, H }, f.hudless.Get(), D3D12_RESOURCE_STATE_COPY_DEST } };
		for (int i = 0; i < (hudless ? 3 : 2); ++i) Call(api.Resource(fg, nullptr, id, &given[i]), "xefgSwapChainD3D12TagFrameResource");
		Call(api.PresentId(fg, id), "xefgSwapChainSetPresentId");
		api.LatencyMarker(latency, id, 3);
		back.Reset();
		while (LookNow() < at) YieldProcessor();
		pictures.push_back({ LookNow(), yaw });
		api.LatencyMarker(latency, id, 4);
		Check(chain->Present(0, 0), "the game's Present");
		api.LatencyMarker(latency, id, 5);
		lastAt = at;
		lastYaw = yaw;
		Messages();
	}

	struct Inputs { ComPtr<ID3D12Resource> motion, depth, hudless; } in[3];
	Gpu& gpu;
	Api api{};
	Handle* fg = nullptr;
	void* latency = nullptr;
	ComPtr<IDXGIFactory2> factory;
	ComPtr<IDXGISwapChain4> chain;
	uint32_t id = 0u, making = 1u;
	double lastAt = 0.0, lastYaw = 1e9;
	std::vector<double> across, up;

public:
	bool camera = false; // the game's camera is known to OptiScaler
};

// Where a shown picture looks to, by the pattern on the wall. near: about there. off: how much is left of the pattern, 0 to 1
inline double LooksTo(const Shown::Picture& p, bool eight, double nearby, double& off, double& panel)
{
	const int w = static_cast<int>(p.rows.Footprint.Width), h = static_cast<int>(p.rows.Footprint.Height);
	const uint8_t* data = nullptr;
	Check(p.pixels->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&data))), "Map");
	const auto value = [&](int x, int y) {
		uint32_t v;
		std::memcpy(&v, data + size_t(y) * p.rows.Footprint.RowPitch + size_t(x) * 4u, 4u);
		return (Level(v, 0, eight) / 1023.0 * 255.0 - 16.0) / 224.0;
	};
	const auto apart = [&](double yaw) {
		double sum = 0.0;
		int n = 0;
		for (const int y : { h / 5, h * 2 / 5, h * 9 / 10 })
			for (int x = w * 4 / 10; x < w * 8 / 10; x += 2, ++n) sum += std::fabs(value(x, y) - LookWall(x, y, w, h, yaw));
		return sum / n;
	};
	double best = nearby;
	off = 1e9;
	const auto search = [&](double from, double to, double step) {
		for (double y = from; y < to; y += step)
			if (const double a = apart(y); a < off) { off = a; best = y; }
	};
	search(nearby - 0.3, nearby + 0.3, 0.004);
	const double rough = best;
	search(rough - 0.004, rough + 0.004, 0.0004);
	panel = 0.0;
	int n = 0;
	for (int y = static_cast<int>(kLookPanel[1]) + 6; y < static_cast<int>(kLookPanel[3]) - 6; y += 2)
		for (int x = static_cast<int>(kLookPanel[0]) + 6; x < static_cast<int>(kLookPanel[2]) - 6; x += 2, ++n) panel += std::fabs(value(x, y) - LookPattern((x + 0.5) / 5.0, (y + 0.5) / 5.0));
	panel /= n;
	p.pixels->Unmap(0u, nullptr);
	return best;
}

// says: the menu's line for Frame Warp when it works, null when it is off
inline int Look(Gpu& gpu, const std::string& folder, uint32_t W, uint32_t H, uint32_t frames, bool eight, bool hudless, bool camera, bool warp)
{
	Game game(gpu, folder, W, H, frames, eight, hudless);
	game.camera = camera;
	game.Start();
	game.Play(6);
	const double began = LookNow();
	const uint32_t before = Shown::count;
	game.Play(10);
	const double took = (LookNow() - began) / 10.0;
	std::printf("%.0f ms from picture to picture, %.1f shown for each\n", took, (Shown::count - before) / 10.0);
	int failures = 0;
	const auto expect = [&](const char* what, bool right, const std::string& detail) {
		std::printf("%s: %s: %s\n", right ? "OK" : "FAIL", what, detail.c_str());
		failures += !right;
	};

	// The game has the mouse for itself, as they do: the cursor can't leave the window and isn't seen
	RECT area{};
	GetWindowRect(game.window, &area);
	SetForegroundWindow(game.window);
	ClipCursor(&area);
	SetCursorPos((area.left + area.right) / 2, (area.top + area.bottom) / 2);
	while (ShowCursor(FALSE) >= 0) {}
	SetCursor(nullptr);
	game.hand = std::make_unique<Hand>((std::min)(1.8, 0.1 / kLookPerCount / (kLookAge + 1.5 * took)));

	const std::string turns = "Frame Warp: The frames are turned with the mouse";
	bool works = false;
	for (int i = 0; i < 40 && !works; ++i)
	{
		game.Play(warp ? 10 : 2);
		if (!warp) break;
		works = MenuSays(turns);
	}
	if (!warp) (void)MenuSays("");
	std::string says;
	for (const std::string& line : gPlugin.shown)
		if (line.find("Frame Warp") != std::string::npos) says += (says.empty() ? "" : " | ") + line;
	if (warp) expect("Frame Warp finds out how the view follows the mouse", works, says + ", after " + std::to_string(game.pictures.size()) + " pictures");

	// How the view follows the mouse is learned with one frame between two pictures: with more of them a software renderer is too slow for it
	game.Make(frames);
	game.Play(6);
	gpu.Wait();
	Sleep(500);
	const uint32_t shownFrom = Shown::count, picturesFrom = static_cast<uint32_t>(game.pictures.size());
	Shown::keep = true;
	const double from = LookNow();
	game.Play(60);
	std::printf("%.0f ms from picture to picture now\n", (LookNow() - from) / 60.0);
	Shown::keep = false;
	game.Play(4);
	gpu.Wait();
	Sleep(300);

	// Each picture is shown after the frames that lead to it
	double off = 0.0, left = 0.0, unlike = 0.0, panels = 0.0, wrong = 0.0;
	int n = 0;
	std::string trail;
	for (const Shown::Picture& p : Shown::all)
	{
		const uint32_t number = p.number - shownFrom;
		const size_t place = picturesFrom + number / (frames + 1u);
		if (place >= game.pictures.size()) continue;
		const double share = (number % (frames + 1u) + 1u) / (frames + 1.0);
		const double drawn = game.pictures[place - 1u].yaw + (game.pictures[place].yaw - game.pictures[place - 1u].yaw) * share, want = game.hand->At(p.at) * kLookPerCount;
		double rest = 0.0, panel = 0.0;
		const double is = LooksTo(p, eight, (drawn + want) * 0.5, rest, panel);
		if (rest > 0.12) { unlike += 1.0; continue; }
		off += std::fabs(want - drawn);
		left += std::fabs(want - is);
		wrong += std::fabs(is - drawn);
		panels += panel;
		++n;
		char step[48];
		std::snprintf(step, sizeof(step), " %.0f/%.0f", (want - drawn) * 1000.0, (is - drawn) * 1000.0);
		if (trail.size() < 1500u) trail += step;
	}
	n = (std::max)(n, 1);
	char detail[320];
	std::snprintf(detail, sizeof(detail), "%d pictures shown, %.0f not like the wall. They are %.4f radians behind the mouse as they were made, %.4f as they are shown", static_cast<int>(Shown::all.size()), unlike, off / n, left / n);
	std::printf("missing/turned, in thousandths of a radian:%s\n", trail.c_str());
	std::string gaps;
	for (uint32_t k = 0; k <= frames; ++k) // k = 0: from the game's picture before to the first frame of the pair
	{
		double sum = 0.0;
		int count = 0;
		for (size_t i = 1; i < Shown::all.size(); ++i)
			if ((Shown::all[i].number - shownFrom) % (frames + 1u) == k) sum += Shown::all[i].at - Shown::all[i - 1].at, ++count;
		gaps += " " + std::to_string(static_cast<int>(sum / (std::max)(count, 1) + 0.5));
	}
	std::printf("ms from one shown frame to the next, the pair's first one first:%s\n", gaps.c_str());
	expect("what is shown can be read", n > static_cast<int>(frames + 1u) * 40, detail);
	if (warp) expect("frames are turned to where the mouse points", works && left < off * 0.45, detail);
	else
	{
		std::snprintf(detail, sizeof(detail), "%.4f radians off on average", wrong / n);
		expect("without Frame Warp they are shown as they were made", wrong / n < 0.004, detail);
	}
	std::snprintf(detail, sizeof(detail), "%.3f off on average, where its brightness goes from 0 to 1", panels / n);
	expect("the interface stands still", panels / n < 0.05, detail);

	// Nothing of XeFG's swap chain is held on to: it can be resized, and made anew for the same window
	game.Resize(W + 64u, H + 36u);
	game.Play(8);
	game.Stop();
	game.Start();
	game.Play(8);
	expect("the swap chain can be resized and made anew", true, MenuSays(turns) ? turns : "");
	game.hand.reset();
	ClipCursor(nullptr);
	game.Stop();
	const uint64_t complaints = gpu.Complaints();
	expect("the debug layer has nothing to say", complaints == 0u, std::to_string(complaints) + " errors");
	std::printf(failures ? "FAILED\n" : "PASSED\n");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), failures ? 1u : 0u); // threads of XeFG's are left
	return 1;
}
} // namespace swapchain
