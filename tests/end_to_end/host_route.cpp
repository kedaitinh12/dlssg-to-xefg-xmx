// SPDX-License-Identifier: GPL-3.0-or-later
//
// XeFG's own swap chain with this mod in it, as a game has them that goes through OptiScaler with FGOutput=XeFG: Intel's libxess_fg.dll makes the frames
// and shows them, and the mod sits in its functions (src/host). On Windows' software renderer. Every picture that gets to the display is looked at.
//
//   host_route <the mod's dll> [-set Key=Value]... [-size 640x360] [-games 16] [-frames 3] [-count 3] [-uint] [-save file] [-against file]
//              [-atmost levels percent] [-better 12] [-log text]... [-hudless] [-grain 6] [-settle 6] [-debug]
//
// libxess_fg.dll and libxell.dll of Intel's XeSS go beside the mod's dll.
//
// -games     how many pictures the game shows
// -frames    how many between two of them Init asks for, 1 without it. The test fails when it isn't as many
// -count     how many SetNumInterpolatedFrames asks for afterwards, as OptiScaler does; without it, it isn't called
// -uint      the depth is a texture of integers that are the bits of its floats
// -save      the generated frames, for another run's -against, which says how far they are apart, and with -atmost fails when it is more
// -better    fails unless they are nearer to the real ones than this, in levels of 1023
// -log       fails unless the mod's log has this
// -hudless   there's an interface, and the game gives its picture without it, too
// -grain     as in end_to_end.cpp: a film grain over the shown picture, which the one without interface doesn't have
// -settle    what is shown up to this one of the game's frames isn't looked at: the mod has to get to know the picture first
// -nosleep   XeLL is on, as XeFG wants it, but the game never sleeps with it
// -debug     Direct3D's debug layer listens, and fails for its errors

#include "host.h"
#include "scene.h"

#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace
{
using Microsoft::WRL::ComPtr;

[[noreturn]] void Stop(const char* what, long code)
{
	std::printf("FAIL: %s 0x%08lx (%ld)\n", what, static_cast<unsigned long>(code), code);
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), 3u);
	std::abort();
}
void Check(HRESULT hr, const char* what) { if (FAILED(hr)) Stop(what, hr); }

// ---- What is used of XeFG's functions, by the names of its headers ----------------------------------------------------------------------------

using Chain = struct xefg_swapchain*;
struct InitParameters
{
	IDXGISwapChain* application;
	uint32_t flags, frames, node, visible;
	ID3D12Heap* buffers;
	uint64_t buffersAt;
	ID3D12Heap* textures;
	uint64_t texturesAt;
	void* library;
	uint32_t ui, unused;
};
static_assert(sizeof(InitParameters) == 0x48);
struct FrameConstants
{
	float view[16], projection[16], jitter[2], motionScale[2];
	uint32_t reset;
	float ms;
};
static_assert(sizeof(FrameConstants) == 152);
struct Tagged
{
	uint32_t type, validity, base[2], size[2];
	ID3D12Resource* resource;
	D3D12_RESOURCE_STATES state;
};
static_assert(sizeof(Tagged) == 40);
enum : uint32_t { kHudless = 0u, kDepth = 1u, kMotion = 2u };

struct Library
{
	HMODULE dll = nullptr;
	explicit Library(const std::filesystem::path& path) : dll(LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH))
	{
		if (!dll) Stop(path.filename().string().c_str(), static_cast<long>(GetLastError()));
	}
	// Its result, which is 0 or a warning above it when it went well
	template <class... A> int32_t operator()(const char* name, A... a) const
	{
		const auto f = reinterpret_cast<int32_t (*)(A...)>(reinterpret_cast<void*>(GetProcAddress(dll, name)));
		if (!f) Stop(name, static_cast<long>(GetLastError()));
		const int32_t r = f(a...);
		if (r < 0) Stop(name, r);
		if (r > 0) std::printf("  %s: warning %d\n", name, r);
		return r;
	}
};
void Say(const char* message, int32_t level, void*)
{
	if (level >= 1) std::printf("  XeFG %d: %s\n", level, message);
}

// ---- What gets to the display -----------------------------------------------------------------------------------------------------------------

struct Display
{
	static inline ComPtr<ID3D12Device> device;
	static inline ComPtr<ID3D12CommandQueue> queue;
	static inline std::mutex mutex;
	static inline std::vector<std::vector<uint32_t>> shown;
	static inline HRESULT(STDMETHODCALLTYPE* present)(IDXGISwapChain*, UINT, UINT) = nullptr;
	static inline HRESULT(STDMETHODCALLTYPE* present1)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*) = nullptr;
	static inline HRESULT(STDMETHODCALLTYPE* create)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**) = nullptr;
	static inline std::atomic<bool> looks{ false };

	static void Look(IDXGISwapChain* chain)
	{
		if (!looks) return;
		const std::lock_guard lock(mutex);
		static ComPtr<ID3D12CommandAllocator> allocator;
		static ComPtr<ID3D12GraphicsCommandList> list;
		static ComPtr<ID3D12Resource> back, read;
		static ComPtr<ID3D12Fence> fence;
		static uint64_t value = 0u;
		if (!fence)
		{
			Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "CreateCommandAllocator");
			Check(device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
			list->Close();
			Check(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
		}
		ComPtr<IDXGISwapChain3> three;
		Check(chain->QueryInterface(IID_PPV_ARGS(&three)), "IDXGISwapChain3");
		Check(three->GetBuffer(three->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&back)), "GetBuffer");
		const D3D12_RESOURCE_DESC d = back->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT at{};
		uint64_t size = 0u;
		device->GetCopyableFootprints(&d, 0u, 1u, 0u, &at, nullptr, nullptr, &size);
		if (!read)
		{
			const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
			const D3D12_RESOURCE_DESC b{ D3D12_RESOURCE_DIMENSION_BUFFER, 0u, size, 1u, 1u, 1u, DXGI_FORMAT_UNKNOWN, { 1u, 0u }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
			Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&read)), "a buffer");
		}
		Check(allocator->Reset(), "the allocator's Reset");
		Check(list->Reset(allocator.Get(), nullptr), "the list's Reset");
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { back.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE };
		list->ResourceBarrier(1u, &b);
		const D3D12_TEXTURE_COPY_LOCATION from{ back.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		D3D12_TEXTURE_COPY_LOCATION to{ read.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		to.PlacedFootprint = at;
		list->CopyTextureRegion(&to, 0u, 0u, 0u, &from, nullptr);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1u, &b);
		Check(list->Close(), "the list's Close");
		ID3D12CommandList* const one[] = { list.Get() };
		queue->ExecuteCommandLists(1u, one);
		queue->Signal(fence.Get(), ++value);
		if (fence->GetCompletedValue() < value)
		{
			const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
			fence->SetEventOnCompletion(value, event);
			if (WaitForSingleObject(event, 60000u) != WAIT_OBJECT_0) Stop("the queue doesn't get done", 0);
			CloseHandle(event);
		}
		const uint8_t* p = nullptr;
		Check(read->Map(0u, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&p))), "Map");
		std::vector<uint32_t> picture(static_cast<size_t>(d.Width) * d.Height);
		for (uint32_t y = 0; y < d.Height; ++y)
			std::memcpy(picture.data() + static_cast<size_t>(y) * d.Width, p + static_cast<size_t>(y) * at.Footprint.RowPitch, static_cast<size_t>(d.Width) * 4u);
		read->Unmap(0u, nullptr);
		back.Reset();
		shown.push_back(std::move(picture));
	}
	static HRESULT STDMETHODCALLTYPE Present(IDXGISwapChain* chain, UINT interval, UINT flags)
	{
		if (!(flags & DXGI_PRESENT_TEST)) Look(chain);
		return present(chain, interval, flags);
	}
	static HRESULT STDMETHODCALLTYPE Present1(IDXGISwapChain1* chain, UINT interval, UINT flags, const DXGI_PRESENT_PARAMETERS* p)
	{
		if (!(flags & DXGI_PRESENT_TEST)) Look(chain);
		return present1(chain, interval, flags, p);
	}
	static HRESULT STDMETHODCALLTYPE Create(IDXGIFactory2* factory, IUnknown* of, HWND window, const DXGI_SWAP_CHAIN_DESC1* d, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* f, IDXGIOutput* o, IDXGISwapChain1** out)
	{
		ComPtr<ID3D12CommandQueue> q;
		const HRESULT hr = create(factory, of, window, d, f, o, out);
		if (SUCCEEDED(hr) && of && SUCCEEDED(of->QueryInterface(IID_PPV_ARGS(&q))))
		{
			std::printf("  a swap chain of %ux%u, format %d, %u buffers, on %s queue\n", d->Width, d->Height, d->Format, d->BufferCount, q == queue ? "the game's" : "another");
			queue = q;
		}
		return hr;
	}
	template <class F> static void Take(void* object, size_t slot, F& real, F ours)
	{
		void** const at = *static_cast<void***>(object) + slot;
		DWORD was = 0u;
		if (!VirtualProtect(at, sizeof(void*), PAGE_READWRITE, &was)) Stop("VirtualProtect", static_cast<long>(GetLastError()));
		real = reinterpret_cast<F>(std::exchange(*at, reinterpret_cast<void*>(ours)));
		VirtualProtect(at, sizeof(void*), was, &was);
	}
};

// Is this in the mod's log?
bool Says(const std::filesystem::path& folder, const std::string& text)
{
	for (const auto& entry : std::filesystem::directory_iterator(folder))
		if (entry.path().extension() == ".log")
		{
			std::ifstream f(entry.path());
			for (std::string line; std::getline(f, line);)
				if (line.find(text) != std::string::npos) return true;
		}
	return false;
}

HWND Window(uint32_t w, uint32_t h)
{
	WNDCLASSW c{};
	c.lpfnWndProc = DefWindowProcW;
	c.hInstance = GetModuleHandleW(nullptr);
	c.lpszClassName = L"host_route";
	RegisterClassW(&c);
	RECT r{ 0, 0, static_cast<LONG>(w), static_cast<LONG>(h) };
	AdjustWindowRect(&r, WS_POPUP, FALSE);
	const HWND window = CreateWindowExW(0u, c.lpszClassName, L"host_route", WS_POPUP | WS_VISIBLE, 0, 0, r.right - r.left, r.bottom - r.top, nullptr, nullptr, c.hInstance, nullptr);
	if (!window) Stop("CreateWindow", static_cast<long>(GetLastError()));
	return window;
}
} // namespace

int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	std::string dll, save, against;
	std::vector<std::string> inTheLog;
	Scene scene;
	scene.W = 320;
	scene.H = 180;
	uint32_t games = 16u, frames = 1u, count = 0u;
	bool integers = false, listen = false, sleeps = true, hudless = false;
	double grain = 0.0;
	uint32_t settles = 0u;
	double atMostLevels = -1.0, atMostPercent = 0.0, better = -1.0;
	gPlugin.settings = { { "overlap", "0" }, { "xefghostmode", "2" }, { "hudtiermodeversion", "2" }, { "vulkanhooks", "false" } };
	bool gaps = false; // every third of the game's frames comes without its camera
	for (int i = 1; i < argc; ++i)
	{
		const std::string a = argv[i];
		const auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
		if (a == "-set")
		{
			const std::string s = next();
			const size_t at = s.find('=');
			if (at == std::string::npos) { std::printf("FAIL: -set %s\n", s.c_str()); return 2; }
			gPlugin.settings[Lower(s.substr(0, at))] = s.substr(at + 1);
		}
		else if (a == "-size") { if (std::sscanf(next(), "%dx%d", &scene.W, &scene.H) != 2) return 2; }
		else if (a == "-games") games = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-frames") frames = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-count") count = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-uint") integers = true;
		else if (a == "-save") save = next();
		else if (a == "-against") against = next();
		else if (a == "-atmost") { atMostLevels = std::atof(next()); atMostPercent = std::atof(next()); }
		else if (a == "-better") better = std::atof(next());
		else if (a == "-log") inTheLog.push_back(next());
		else if (a == "-debug") listen = true;
		else if (a == "-nosleep") sleeps = false;
		else if (a == "-gaps") gaps = true;
		else if (a == "-hudless") hudless = true;
		else if (a == "-grain") grain = std::atof(next());
		else if (a == "-settle") settles = static_cast<uint32_t>(std::atoi(next()));
		else if (a[0] == '-') { std::printf("FAIL: %s?\n", a.c_str()); return 2; }
		else dll = a;
	}
	const auto folder = std::filesystem::absolute(dll).parent_path();
	const uint32_t W = static_cast<uint32_t>(scene.W), H = static_cast<uint32_t>(scene.H);

	if (listen)
	{
		SetEnvironmentVariableA("XEFG_DEBUG_LAYER", "1"); // its device isn't the runtime's, and the mod leaves such ones alone otherwise
		ComPtr<ID3D12Debug> debug;
		Check(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)), "the debug layer isn't there");
		debug->EnableDebugLayer();
	}
	// The mod is there before the game makes anything, as OptiScaler loads it
	const OptiPluginApi api = MakeApi();
	const Library mod(std::filesystem::absolute(dll));
	const auto init = reinterpret_cast<PFN_OptiPluginInit>(reinterpret_cast<void*>(GetProcAddress(mod.dll, OPTI_PLUGIN_INIT_NAME)));
	if (!init || !init(&api, &gPlugin)) { std::printf("FAIL: OptiPluginInit\n"); return 3; }

	ComPtr<IDXGIFactory4> factory;
	Check(CreateDXGIFactory2(0u, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
	ComPtr<IDXGIAdapter> warp;
	Check(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)), "EnumWarpAdapter");
	ComPtr<ID3D12Device> device;
	Check(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
	ComPtr<ID3D12InfoQueue> messages;
	if (SUCCEEDED(device.As(&messages))) messages->SetMessageCountLimit(~0ull);
	const D3D12_COMMAND_QUEUE_DESC q{ D3D12_COMMAND_LIST_TYPE_DIRECT };
	ComPtr<ID3D12CommandQueue> queue;
	Check(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
	Display::device = device;
	Display::queue = queue;

	DXGI_SWAP_CHAIN_DESC1 d{};
	d.Width = W;
	d.Height = H;
	d.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
	d.SampleDesc.Count = 1u;
	d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	d.BufferCount = 3u;
	d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	{
		// All swap chains have the same functions
		ComPtr<IDXGISwapChain1> any;
		const HWND other = Window(W, H);
		Check(factory->CreateSwapChainForHwnd(queue.Get(), other, &d, nullptr, nullptr, &any), "CreateSwapChainForHwnd");
		Display::Take(any.Get(), 8u, Display::present, &Display::Present);
		Display::Take(any.Get(), 22u, Display::present1, &Display::Present1);
		Display::Take(static_cast<IDXGIFactory2*>(factory.Get()), 15u, Display::create, &Display::Create);
		any.Reset();
		DestroyWindow(other);
	}

	const Library xefg(folder / "libxess_fg.dll"), xell(folder / "libxell.dll");
	{
		// The mod gets into it on a thread of its own, soon after it was loaded. OptiScaler takes longer than that until it uses it
		int tries = 0;
		while (!Says(folder, "xefg_host \"attach\"") && tries < 100) Sleep(100), ++tries;
		if (tries == 100) std::printf("the mod's log says nothing of XeFG\n");
	}
	Chain chain = nullptr;
	void* latency = nullptr;
	xefg("xefgSwapChainD3D12CreateContext", device.Get(), &chain);
	xefg("xefgSwapChainSetLoggingCallback", chain, 0, &Say, static_cast<void*>(nullptr));
	xell("xellD3D12CreateContext", device.Get(), &latency);
	const struct { uint32_t us, on; } sleep{ 0u, 1u };
	xell("xellSetSleepMode", latency, &sleep);
	xefg("xefgSwapChainSetLatencyReduction", chain, latency);
	const HWND window = Window(W, H);
	InitParameters parameters{};
	parameters.flags = 1u; // the depth is inverted
	parameters.frames = frames;
	xefg("xefgSwapChainD3D12InitFromSwapChainDesc", chain, window, const_cast<const DXGI_SWAP_CHAIN_DESC1*>(&d), static_cast<const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*>(nullptr), queue.Get(),
		static_cast<IDXGIFactory2*>(factory.Get()), const_cast<const InitParameters*>(&parameters));
	ComPtr<IDXGISwapChain3> game; // what the game takes for its swap chain
	xefg("xefgSwapChainD3D12GetSwapChainPtr", chain, &__uuidof(IDXGISwapChain3), reinterpret_cast<void**>(game.GetAddressOf()));
	xefg("xefgSwapChainSetEnabled", chain, 1u);
	if (count) xefg("xefgSwapChainSetNumInterpolatedFrames", chain, count);
	else count = frames;

	// ---- The game ---------------------------------------------------------------------------------------------------------------------------
	struct Kept
	{
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12Resource> motion, depth, alone, upload[4];
		uint64_t done = 0u;
	} kept[3];
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence;
	uint64_t value = 0u;
	Check(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
	const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	const auto wait = [&](uint64_t until) {
		if (fence->GetCompletedValue() >= until) return;
		fence->SetEventOnCompletion(until, event);
		if (WaitForSingleObject(event, 60000u) != WAIT_OBJECT_0) Stop("the game's queue doesn't get done", device->GetDeviceRemovedReason());
	};
	constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	const auto texture = [&](DXGI_FORMAT format) {
		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		const D3D12_RESOURCE_DESC t{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0u, W, H, 1u, 1u, format, { 1u, 0u }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE };
		ComPtr<ID3D12Resource> r;
		Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &t, kRead, nullptr, IID_PPV_ARGS(&r)), "a texture");
		return r;
	};
	for (Kept& k : kept)
	{
		Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&k.allocator)), "CreateCommandAllocator");
		k.motion = texture(DXGI_FORMAT_R16G16_FLOAT);
		k.depth = texture(integers ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R32_FLOAT);
		if (hudless) k.alone = texture(DXGI_FORMAT_R10G10B10A2_UNORM);
	}
	Check(device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, kept[0].allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
	list->Close();
	const auto put = [&](ID3D12Resource* to, D3D12_RESOURCE_STATES state, const void* data, ComPtr<ID3D12Resource>& through) {
		const D3D12_RESOURCE_DESC t = to->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT at{};
		uint64_t size = 0u;
		device->GetCopyableFootprints(&t, 0u, 1u, 0u, &at, nullptr, nullptr, &size);
		if (!through)
		{
			const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_UPLOAD };
			const D3D12_RESOURCE_DESC b{ D3D12_RESOURCE_DIMENSION_BUFFER, 0u, size, 1u, 1u, 1u, DXGI_FORMAT_UNKNOWN, { 1u, 0u }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
			Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&through)), "a buffer");
		}
		uint8_t* p = nullptr;
		Check(through->Map(0u, nullptr, reinterpret_cast<void**>(&p)), "Map");
		for (uint32_t y = 0; y < H; ++y) // four bytes a pixel, all of them
			std::memcpy(p + static_cast<size_t>(y) * at.Footprint.RowPitch, static_cast<const uint8_t*>(data) + static_cast<size_t>(y) * W * 4u, static_cast<size_t>(W) * 4u);
		through->Unmap(0u, nullptr);
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { to, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, state, D3D12_RESOURCE_STATE_COPY_DEST };
		list->ResourceBarrier(1u, &b);
		const D3D12_TEXTURE_COPY_LOCATION target{ to, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		D3D12_TEXTURE_COPY_LOCATION from{ through.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		from.PlacedFootprint = at;
		list->CopyTextureRegion(&target, 0u, 0u, 0u, &from, nullptr);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1u, &b);
	};
	const auto half = [](float f) {
		uint32_t b;
		std::memcpy(&b, &f, 4u);
		const uint32_t e = (b >> 23) & 255u;
		return static_cast<uint16_t>(e < 113u ? (b >> 16) & 0x8000u : ((b >> 16) & 0x8000u) | ((e - 112u) << 10) | ((b >> 13) & 1023u));
	};

	Scene seen = scene;
	seen.grain = grain;
	Display::looks = true;
	for (uint32_t k = 0; k < games; ++k)
	{
		const uint32_t id = k + 1u;
		if (sleeps) xell("xellSleep", latency, id);
		for (int marker = 0; marker < 3; ++marker) xell("xellAddMarkerData", latency, id, marker);
		Kept& now = kept[k % 3u];
		wait(now.done);
		Check(now.allocator->Reset(), "the allocator's Reset");
		Check(list->Reset(now.allocator.Get(), nullptr), "the list's Reset");
		ComPtr<ID3D12Resource> back;
		Check(game->GetBuffer(game->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&back)), "the game's GetBuffer");
		std::vector<uint16_t> motion(size_t(W) * H * 2u);
		std::vector<float> depth(size_t(W) * H);
		for (uint32_t y = 0; y < H; ++y)
			for (uint32_t x = 0; x < W; ++x)
			{
				const size_t i = size_t(y) * W + x;
				const bool own = scene.InDisc(x + 0.5, y + 0.5, k);
				for (int c = 0; c < 2; ++c) motion[i * 2u + c] = half(static_cast<float>(-(own ? scene.disc : scene.pan)[c]));
				depth[i] = own ? 0.6f : 0.2f;
			}
		put(back.Get(), D3D12_RESOURCE_STATE_PRESENT, Picture(seen, k, false, hudless).data(), now.upload[0]);
		put(now.motion.Get(), kRead, motion.data(), now.upload[1]);
		put(now.depth.Get(), kRead, depth.data(), now.upload[2]);
		if (hudless)
		{
			put(now.alone.Get(), kRead, Picture(scene, k, false, false).data(), now.upload[3]);
			const Tagged alone{ kHudless, 0u, { 0u, 0u }, { W, H }, now.alone.Get(), kRead };
			xefg("xefgSwapChainD3D12TagFrameResource", chain, static_cast<ID3D12CommandList*>(list.Get()), id, &alone);
		}
		const Tagged tags[2] = { { kMotion, 0u, { 0u, 0u }, { W, H }, now.motion.Get(), kRead }, { kDepth, 0u, { 0u, 0u }, { W, H }, now.depth.Get(), kRead } };
		for (const Tagged& t : tags) xefg("xefgSwapChainD3D12TagFrameResource", chain, static_cast<ID3D12CommandList*>(list.Get()), id, &t);
		FrameConstants f{};
		for (int i = 0; i < 4; ++i) f.view[i * 5] = 1.0f;
		const float tall = 1.0f / std::tan(static_cast<float>(Scene::kFov) * 0.5f);
		f.projection[0] = tall * static_cast<float>(H) / static_cast<float>(W);
		f.projection[5] = tall;
		f.projection[11] = 1.0f;
		f.projection[14] = 0.1f; // inverted, without an end
		if (gaps && k % 3u == 2u) // a frame without the game's camera, as OptiScaler hands it on
			for (int i = 0; i < 16; ++i) f.view[i] = f.projection[i] = 0.0f;
		f.motionScale[0] = f.motionScale[1] = 1.0f;
		f.reset = k == 0u;
		f.ms = 33.3f;
		xefg("xefgSwapChainTagFrameConstants", chain, id, const_cast<const FrameConstants*>(&f));
		Check(list->Close(), "the list's Close");
		ID3D12CommandList* const one[] = { list.Get() };
		queue->ExecuteCommandLists(1u, one);
		queue->Signal(fence.Get(), now.done = ++value);
		xell("xellAddMarkerData", latency, id, 3);
		xefg("xefgSwapChainSetPresentId", chain, id);
		xell("xellAddMarkerData", latency, id, 4);
		Check(game->Present(0u, 0u), "the game's Present");
		xell("xellAddMarkerData", latency, id, 5);
		MSG m;
		while (PeekMessageW(&m, nullptr, 0u, 0u, PM_REMOVE)) DispatchMessageW(&m);
		if (k < 2u) Sleep(500); // time for its pipelines
	}
	wait(value);
	Sleep(1500);
	Display::looks = false;

	// ---- What was shown -----------------------------------------------------------------------------------------------------------------------
	const std::lock_guard lock(Display::mutex);
	bool ok = true;
	std::vector<std::vector<uint32_t>> real(games), between((games - 1u) * count);
	for (uint32_t k = 0; k < games; ++k) real[k] = Picture(scene, k, false, hudless);
	const auto when = [&](size_t i) { return static_cast<double>(i / count) + static_cast<double>(i % count + 1u) / (count + 1.0); };
	for (size_t i = 0; i < between.size(); ++i) between[i] = Picture(scene, when(i), false, hudless);
	const auto apart = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
		double all = 0.0;
		if (a.size() != b.size()) return 1.0e9;
		for (size_t i = 0; i < a.size(); ++i)
			for (int c = 0; c < 3; ++c) all += std::abs(Level(a[i], c, false) - Level(b[i], c, false)) / 3.0;
		return all / static_cast<double>(a.size());
	};
	std::map<uint32_t, std::vector<uint32_t>> all; // by the place in between. Which ones the display got at first isn't the same each time
	double away = 0.0;
	uint32_t generated = 0u, own = 0u;
	std::printf("%zu pictures got to the display\n", Display::shown.size());
	for (const auto& picture : Display::shown)
	{
		double best[2] = { 1.0e9, 1.0e9 };
		size_t at[2]{};
		for (size_t k = 0; k < real.size(); ++k)
			if (const double v = apart(picture, real[k]); v < best[0]) best[0] = v, at[0] = k;
		for (size_t k = 0; k < between.size(); ++k)
			if (const double v = apart(picture, between[k]); v < best[1]) best[1] = v, at[1] = k;
		const bool made = best[1] < best[0];
		if ((made ? at[1] / count : at[0]) < settles) continue;
		std::printf("  %s %.2f: %.2f\n", made ? "between, at" : "the game's", made ? when(at[1]) : static_cast<double>(at[0]), made ? best[1] : best[0]);
		if (!made) { ++own; continue; }
		++generated;
		away += best[1];
		all.try_emplace(static_cast<uint32_t>(at[1]), picture);
	}
	away /= (std::max)(generated, 1u);
	std::printf("%u of the game's %u, %u generated, %.2f of 1023 from the real picture\n", own, games, generated, away);
	// The first two pictures may be without any: there is no other before them, or the pipelines aren't there yet
	const size_t due = between.size() - (std::min)(between.size(), size_t{ settles } * count);
	if (generated > due || generated + 2u * count < due)
	{
		std::printf("FAIL: %u generated, not %zu\n", generated, due);
		ok = false;
	}
	if (better >= 0.0 && away > better) { std::printf("FAIL: %.2f away, more than %.2f\n", away, better); ok = false; }
	if (!save.empty())
	{
		std::ofstream f(save, std::ios::binary);
		for (const auto& [place, picture] : all)
		{
			f.write(reinterpret_cast<const char*>(&place), 4);
			f.write(reinterpret_cast<const char*>(picture.data()), static_cast<std::streamsize>(picture.size() * 4u));
		}
	}
	if (!against.empty())
	{
		std::ifstream f(against, std::ios::binary);
		std::vector<uint32_t> other(size_t(W) * H);
		size_t both = 0u;
		double most = 0.0;
		uint64_t two = 0u;
		for (uint32_t place = 0u; f.read(reinterpret_cast<char*>(&place), 4) &&
			f.read(reinterpret_cast<char*>(other.data()), static_cast<std::streamsize>(other.size() * 4u));)
		{
			const auto same = all.find(place);
			if (same == all.end() || same->second.size() != other.size()) continue;
			both += other.size();
			for (size_t p = 0; p < other.size(); ++p)
			{
				double by = 0.0;
				for (int c = 0; c < 3; ++c) by = (std::max)(by, std::abs(Level(same->second[p], c, false) - Level(other[p], c, false)));
				most = (std::max)(most, by);
				two += by > 1.5;
			}
		}
		const size_t enough = between.size() / 2u * other.size();
		const double percent = 100.0 * static_cast<double>(two) / static_cast<double>((std::max)(both, size_t{ 1 }));
		std::printf("against %s: %zu pictures of the same places, at most %.0f levels, %.4f %% by two or more\n", against.c_str(), both / other.size(), most, percent);
		if (both < enough || (atMostLevels >= 0.0 && (most > atMostLevels || percent > atMostPercent))) ok = false;
	}
	// The mod's own count of what Intel's swap chain shows, which it has after 16 pictures
	if (games >= 24u && !Says(folder, "XeFG host: Intel's swap chain showed "))
	{
		std::printf("FAIL: the log doesn't say how many frames Intel's swap chain showed\n");
		ok = false;
	}
	for (const std::string& text : inTheLog)
	{
		const bool there = Says(folder, text);
		std::printf("the log %s \"%s\"\n", there ? "says" : "doesn't say", text.c_str());
		ok = ok && there;
	}
	if (messages)
	{
		uint64_t errors = 0u;
		for (uint64_t i = 0; i < messages->GetNumStoredMessages(); ++i)
		{
			SIZE_T size = 0u;
			messages->GetMessage(i, nullptr, &size);
			std::vector<uint8_t> bytes(size);
			auto* const m = reinterpret_cast<D3D12_MESSAGE*>(bytes.data());
			if (FAILED(messages->GetMessage(i, m, &size)) || m->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
			if (errors++ < 8u) std::printf("  %s\n", m->pDescription);
		}
		std::printf("debug layer errors: %llu\n", static_cast<unsigned long long>(errors));
		ok = ok && errors == 0u;
	}
	std::printf("%s\n", ok ? "OK" : "FAIL");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), ok ? 0u : 1u); // XeFG's and the mod's threads may still be at it
	return 1;
}
