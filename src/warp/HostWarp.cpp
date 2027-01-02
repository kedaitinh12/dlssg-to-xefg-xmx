// SPDX-License-Identifier: GPL-3.0-or-later

#include "HostWarp.h"

#include "../Log.h"
#include "../Plugin.h"
#include "../StackRoom.h"
#include "../Util.h"
#include "../XeFG.h"
#include "../standalone/Dx12.h"
#include "../standalone/Mouse.h"
#include "LateTurn.h"
#include "QueueWait.h"

#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <mutex>
#include <string>
#include <thread>

#include "XemfgHostWarpDraw.h"
#include "XemfgHostWarpHold.h"
#include "XemfgHostWarpKeep.h"
#include "XemfgHostWarpNear.h"
#include "XemfgHostWarpOrbit.h"
#include "XemfgHostWarpRecall.h"
#include "XemfgHostWarpTake.h"
#include "XemfgWarpHold.h"

using Microsoft::WRL::ComPtr;
using xemfg_standalone::MakeResource;
using xemfg_standalone::Transition;

namespace xemfg_warp::host
{
namespace
{
constexpr auto kCommon = D3D12_RESOURCE_STATE_COMMON; // what a back buffer is in when it's shown
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto kFrom = D3D12_RESOURCE_STATE_COPY_SOURCE;
constexpr auto kTo = D3D12_RESOURCE_STATE_COPY_DEST;
constexpr uint32_t kGridX = 32u, kGridY = 18u, kPlaces = kGridX * kGridY;
constexpr uint32_t kLists = 8u;
static_assert(kLists <= LateTurn::kSlots && sizeof(OrbitConstants) <= LateTurn::kMost && sizeof(RecallConstants) <= LateTurn::kMost);
constexpr uint32_t kCopyViews = 5u, kNearViews = 3u, kTakeViews = 9u + kCopyViews + kNearViews, kHoldViews = 5u, kDrawViews = 6u, kKeepViews = 3u;
constexpr uint32_t kListViews = 2u * kHoldViews + kDrawViews + kKeepViews;
constexpr uint32_t kViews = Pairs::kKept * kTakeViews + kLists * kListViews;

int64_t Now() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}

int64_t TicksPerSecond() noexcept
{
	LARGE_INTEGER f{};
	QueryPerformanceFrequency(&f);
	return f.QuadPart;
}

// As in the standalone: the mouse turns the view while the game has it for itself. Null then
const char* Resting(HWND window) noexcept
{
	CURSORINFO c{ sizeof(c) };
	if (GetCursorInfo(&c) && (c.flags & CURSOR_SHOWING) != 0u && c.hCursor != nullptr)
		return "Paused while there is a cursor";
	const HWND front = GetForegroundWindow();
	return front != nullptr && GetAncestor(front, GA_ROOT) == GetAncestor(window, GA_ROOT) ? nullptr : "Paused, another window has the mouse";
}

// XEFG_TEST_WARP_TURN: every frame is turned by so many thousandths of a radian, for the tests, which have no hand on a mouse. 0: as ever
double TestTurn() noexcept
{
	static const double turn = [] {
		char text[32]{};
		const DWORD n = GetEnvironmentVariableA("XEFG_TEST_WARP_TURN", text, static_cast<DWORD>(sizeof(text)));
		return n > 0u && n < sizeof(text) ? std::atof(text) / 1000.0 : 0.0;
	}();
	return turn;
}

// A texture that is sRGB can't be seen in another way
DXGI_FORMAT ViewFormat(ID3D12Resource* texture) noexcept
{
	const DXGI_FORMAT f = texture->GetDesc().Format;
	return f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ? f : TypedFormat(f);
}

// How a depth is read: as a number, or as the bits of one. Unknown: it can't be
struct DepthViews
{
	DXGI_FORMAT number = DXGI_FORMAT_UNKNOWN, bits = DXGI_FORMAT_UNKNOWN;
	explicit operator bool() const noexcept { return number != DXGI_FORMAT_UNKNOWN || bits != DXGI_FORMAT_UNKNOWN; }
};
DepthViews ViewsOfDepth(const xefgd_resource_t& depth) noexcept
{
	if (!depth.pResource || depth.size.x == 0u || depth.size.y == 0u)
		return {};
	const D3D12_RESOURCE_DESC d = depth.pResource->GetDesc();
	if (d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count != 1u || (d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) != 0u ||
		uint64_t{ depth.base.x } + depth.size.x > d.Width || uint64_t{ depth.base.y } + depth.size.y > d.Height)
		return {};
	switch (d.Format)
	{
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
		return { DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS };
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT:
		return { DXGI_FORMAT_R24_UNORM_X8_TYPELESS };
	case DXGI_FORMAT_R32_UINT:
		return { DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_R32_UINT };
	default:
		break;
	}
	const DXGI_FORMAT f = TypedFormat(d.Format);
	return { f == DXGI_FORMAT_R32_FLOAT || f == DXGI_FORMAT_R16_UNORM || f == DXGI_FORMAT_R16_FLOAT ? f : DXGI_FORMAT_UNKNOWN };
}

// XeMFG-Host.exe listens to the mouse (src/standalone/Mouse.h). It is in the package's folder "standalone": beside this dll, or beside one of the
// folders that the dll is in
std::filesystem::path Listener()
{
	std::error_code error;
	std::filesystem::path folder = ThisModulePath().parent_path();
	for (int up = 0; up < 4 && !folder.empty(); ++up)
	{
		for (const std::filesystem::path& p : { folder / L"XeMFG-Host.exe", folder / L"standalone" / L"XeMFG-Host.exe" })
			if (std::filesystem::is_regular_file(p, error))
				return p;
		if (folder == folder.parent_path())
			break;
		folder = folder.parent_path();
	}
	return ThisModulePath().parent_path() / L"XeMFG-Host.exe";
}

double VerticalFov(const float projection[16]) noexcept
{
	const float m = projection[5];
	return projection[15] == 0.0f && std::isfinite(m) && std::fabs(m) > 0.2f && std::fabs(m) < 12.0f ? 2.0 * std::atan(1.0 / std::fabs(m)) : 0.0; // it doesn't say
}

class HostWarp
{
public:
	HostWarp() noexcept : look(TicksPerSecond()), late([this] { Again(); }) {}

	void Attach(const void* handle, IDXGISwapChain* made, ID3D12CommandQueue* itsQueue, bool depthReversed) noexcept;
	void Detach(const void* handle) noexcept;
	bool Take(ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params) noexcept;
	void Pause() noexcept;
	void BeforePresent(From from, uint64_t place) noexcept;

	std::atomic<bool> active{ false };     // attached, and on or not faded out yet
	std::atomic<const char*> state{ nullptr };
	std::atomic<double> begins{ -1.0 }; // Begins()
	std::atomic<double> weaponEnds{ 0.0 }; // WeaponEnds()
	std::atomic<double> orbitAhead{ 0.0 }; // OrbitAhead()
	QueueWait wait; // its numbers are for any thread
	NextCamera nextCamera; // Told() is for any thread

private:
	struct Slot
	{
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
		uint64_t through = 0u;
	};
	struct Kept
	{
		ComPtr<ID3D12Resource> motion, grid, places; // places: grid, for the processor
		ComPtr<ID3D12Resource> picture;              // the pair's newer one, without the interface if the game gives that
		bool bare = false;                           // it does
		ComPtr<ID3D12Resource> deep;                 // how near its places are, only there once it's asked for
	};

	bool Prepare(ID3D12Device* d, uint32_t w, uint32_t h, DXGI_FORMAT f) noexcept;
	void Stop(const char* why, HRESULT hr) noexcept;
	void Release() noexcept;
	void Read(Pair& p) noexcept;
	void Observe(const Pair& p, const Turn& turn) noexcept;
	void Hold(ID3D12GraphicsCommandList* list, uint32_t views, Pair& p, bool learn) noexcept;
	bool Remembers() noexcept;
	bool Orbits() noexcept;
	bool Latches() noexcept;
	Turn Lacks(const Pair& p, double share, double part, int64_t now) const noexcept;
	void Again() noexcept;
	void Keep(ID3D12GraphicsCommandList* list, uint32_t views, const Pair& p) noexcept;
	void Draw(ID3D12GraphicsCommandList* list, uint32_t views, ID3D12Resource* buffer, const Pair& p, const Pair* older, double share, double part, bool latches, int64_t now) noexcept;
	D3D12_CPU_DESCRIPTOR_HANDLE Cpu(uint32_t view) const noexcept;
	D3D12_GPU_DESCRIPTOR_HANDLE Gpu(uint32_t view) const noexcept;
	void Picture(ID3D12Resource* texture, uint32_t view) const noexcept;
	void View(ID3D12Resource* texture, DXGI_FORMAT format, uint32_t view) const noexcept; // null: it reads as 0

	std::mutex mutex; // never held around a call of the swap chain's: one of those can wait for the window's thread
	const void* context = nullptr;
	std::atomic<IDXGISwapChain3*> chain{ nullptr }; // XeFG's, without a reference
	HWND window = nullptr;
	bool reversed = false; // the depth
	bool failed = false;

	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12Fence> fence;
	uint64_t signalled = 0u;
	ComPtr<ID3D12RootSignature> takeRoot, holdRoot, drawRoot;
	ComPtr<ID3D12PipelineState> takePso, holdPso, drawPso;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12Resource> held[2], wide, shown;
	ComPtr<ID3D12RootSignature> keepRoot, recallRoot; // these are only there once they are asked for
	ComPtr<ID3D12PipelineState> keepPso, recallPso;
	ComPtr<ID3D12Resource> before; // the scene by direction
	SeenBefore seen;
	bool cantRemember = false;
	ComPtr<ID3D12RootSignature> nearRoot, aroundRoot, orbitRoot; // and these
	ComPtr<ID3D12PipelineState> nearPso, aroundPso, orbitPso;
	bool cantOrbit = false;
	ComPtr<ID3D12RootSignature> lateDrawRoot, lateRecallRoot, lateOrbitRoot; // and these
	ComPtr<ID3D12PipelineState> lateDrawPso, lateRecallPso, lateOrbitPso;
	bool cantLatch = false, lateTold = false;
	std::array<Slot, kLists> slots;
	std::array<Kept, Pairs::kKept> kept;
	uint32_t viewSize = 0u, next = 0u, width = 0u, height = 0u, mapWidth = 0u, mapHeight = 0u, turns = 0u;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	uint32_t turned = 0u; // frames
	bool waitTold = false;
	bool ready = false, fresh = true;

	xemfg_standalone::Mouse mouse;
	std::thread starter;
	std::atomic<bool> listens{ false }, deaf{ false }; // the one or the other when the starter is through
	InputLook look;
	Pairs pairs;
	CameraTrust camera;
	Fade fade;
	Figure figure;
	Weapon weapon;
	Orbit orbit;
	double orbitBegin = 0.0; // where the picture begins, which its unit is
	bool orbitTold = false;
	Turn last;
	Lens lens;
	Rim rim;
	double focal = 0.0;
	uint64_t observed = 0u, certain = 0u; // the newest pair that look has, and the one whose interface is in `wide`
	uint32_t doubt = 0u;                  // pictures for which what the game says of its interface isn't believed
	int64_t drawnAt = 0;
	bool told = false;

	struct Following // the frame that was sent last, while its turn is still worked out anew
	{
		bool is = false, around = false;
		Pair pair;
		double share = 0.0, part = 0.0;
		Way about;
		RecallConstants constants{}; // or only the first of them
		uint32_t bytes = 0u;
	} follow;

public:
	LateTurn late; // its numbers are for any thread. The last one here: its thread uses the rest
};

HostWarp& The() noexcept
{
	static HostWarp* const the = new HostWarp(); // stays: threads of XeFG's can outlive this dll's globals
	return *the;
}

D3D12_CPU_DESCRIPTOR_HANDLE HostWarp::Cpu(uint32_t view) const noexcept
{
	D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart();
	h.ptr += static_cast<SIZE_T>(view) * viewSize;
	return h;
}

D3D12_GPU_DESCRIPTOR_HANDLE HostWarp::Gpu(uint32_t view) const noexcept
{
	D3D12_GPU_DESCRIPTOR_HANDLE h = heap->GetGPUDescriptorHandleForHeapStart();
	h.ptr += static_cast<UINT64>(view) * viewSize;
	return h;
}

// A view of a texture, or of nothing
void HostWarp::Picture(ID3D12Resource* texture, uint32_t view) const noexcept
{
	View(texture, texture ? ViewFormat(texture) : DXGI_FORMAT_R8G8B8A8_UNORM, view);
}

void HostWarp::View(ID3D12Resource* texture, DXGI_FORMAT f, uint32_t view) const noexcept
{
	D3D12_SHADER_RESOURCE_VIEW_DESC s{};
	s.Format = f;
	s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	s.Texture2D.MipLevels = 1u;
	device->CreateShaderResourceView(texture, &s, Cpu(view));
}

void HostWarp::Stop(const char* why, HRESULT hr) noexcept
{
	failed = true;
	state.store(why, std::memory_order_release);
	active.store(false, std::memory_order_release);
	Log::Warn("frame_warp \"state\":\"stopped\",\"reason\":\"{}\",\"hr\":\"0x{:08X}\"", why, static_cast<uint32_t>(hr));
}

void HostWarp::Attach(const void* handle, IDXGISwapChain* made, ID3D12CommandQueue* itsQueue, bool depthReversed) noexcept
{
	// The swap chain's own calls come before the lock
	ComPtr<IDXGISwapChain3> three;
	HWND itsWindow = nullptr;
	if (made && SUCCEEDED(made->QueryInterface(IID_PPV_ARGS(&three))))
		(void)three->GetHwnd(&itsWindow);
	const std::lock_guard lock(mutex);
	if (context && context != handle)
		return; // another one of the game's windows
	context = handle;
	Release();
	failed = false;
	if (!three || !itsQueue)
	{
		Stop("XeFG's swap chain wasn't found", E_NOINTERFACE);
		return;
	}
	const D3D12_COMMAND_LIST_TYPE type = itsQueue->GetDesc().Type;
	if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE)
	{
		Stop("XeFG shows its frames on a queue that only copies", E_NOTIMPL);
		return;
	}
	queue = itsQueue;
	window = itsWindow;
	reversed = depthReversed;
	begins.store(-1.0, std::memory_order_relaxed);
	weapon = {};
	weaponEnds.store(0.0, std::memory_order_relaxed);
	orbit = {};
	orbitBegin = 0.0;
	orbitTold = false;
	orbitAhead.store(0.0, std::memory_order_relaxed);
	chain.store(three.Get(), std::memory_order_release);
	Log::Info("frame_warp \"state\":\"attached\",\"queue\":\"{}\"", type == D3D12_COMMAND_LIST_TYPE_DIRECT ? "direct" : "compute");
}

void HostWarp::Detach(const void* handle) noexcept
{
	const std::lock_guard lock(mutex);
	if (!context || context != handle)
		return;
	context = nullptr;
	active.store(false, std::memory_order_release);
	chain.store(nullptr, std::memory_order_release);
	Release();
	queue.Reset();
	state.store(nullptr, std::memory_order_release);
}

// Everything that belongs to one swap chain and size
void HostWarp::Release() noexcept
{
	bool passed = true;
	if (fence && fence->GetCompletedValue() < signalled)
	{
		const HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
		passed = event && SUCCEEDED(fence->SetEventOnCompletion(signalled, event)) && WaitForSingleObject(event, 2000) == WAIT_OBJECT_0;
		if (event)
			CloseHandle(event);
	}
	const auto drop = [&](auto&... all) { (void)std::initializer_list<int>{ (passed ? (void)all.Reset() : (void)all.Detach(), 0)... }; }; // or it is left to the graphics card
	for (Slot& s : slots)
	{
		drop(s.list, s.allocator);
		s.through = 0u;
	}
	for (Kept& k : kept)
		drop(k.motion, k.grid, k.places, k.picture, k.deep);
	follow.is = false;
	late.Leave(passed);
	drop(lateDrawPso, lateRecallPso, lateOrbitPso, lateDrawRoot, lateRecallRoot, lateOrbitRoot);
	drop(held[0], held[1], wide, shown, heap, takePso, holdPso, drawPso, takeRoot, holdRoot, drawRoot, before, keepPso, recallPso, keepRoot, recallRoot, nearPso, aroundPso, orbitPso, nearRoot, aroundRoot, orbitRoot);
	seen = {};
	cantRemember = cantOrbit = cantLatch = false;
	fence.Reset();
	device.Reset();
	signalled = 0u;
	next = turns = 0u;
	pairs = {};
	observed = certain = 0u;
	doubt = 0u;
	look.Break();
	fresh = true;
	figure = {};
	ready = false;
}

bool HostWarp::Prepare(ID3D12Device* d, uint32_t w, uint32_t h, DXGI_FORMAT f) noexcept
{
	if (ready && device.Get() == d && width == w && height == h && format == f)
		return true;
	Release();
	if (w < 256u || h < 144u)
		return false;
	D3D12_FEATURE_DATA_FORMAT_SUPPORT support{ f, D3D12_FORMAT_SUPPORT1_NONE, D3D12_FORMAT_SUPPORT2_NONE };
	if (FAILED(d->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) ||
		(support.Support1 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) == 0u)
	{
		Stop("The graphics card can't write the picture's format", E_NOTIMPL);
		return false;
	}
	device = d;
	width = w;
	height = h;
	format = f;
	mapWidth = (w + 1u) / 2u;
	mapHeight = (h + 1u) / 2u;
	viewSize = d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

	HRESULT hr = d->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
	const auto pipeline = [&](const void* code, size_t bytes, ID3D12RootSignature* root, ComPtr<ID3D12PipelineState>& out) {
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root;
		p.CS = { code, bytes };
		if (SUCCEEDED(hr)) hr = stack_room::ComputePipeline(d, &p, IID_PPV_ARGS(&out));
	};
	if (SUCCEEDED(hr)) hr = xemfg_standalone::MakeRootSignature(d, 22u, 7u, 2u, takeRoot);
	if (SUCCEEDED(hr)) hr = xemfg_standalone::MakeRootSignature(d, 52u, 3u, 2u, holdRoot);
	if (SUCCEEDED(hr)) hr = xemfg_standalone::MakeRootSignature(d, 24u, 4u, 1u, drawRoot);
	pipeline(g_XemfgHostWarpTake, sizeof(g_XemfgHostWarpTake), takeRoot.Get(), takePso);
	pipeline(g_XemfgWarpHold, sizeof(g_XemfgWarpHold), holdRoot.Get(), holdPso);
	pipeline(g_XemfgHostWarpDraw, sizeof(g_XemfgHostWarpDraw), drawRoot.Get(), drawPso);
	const D3D12_DESCRIPTOR_HEAP_DESC views{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kViews, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u };
	if (SUCCEEDED(hr)) hr = d->CreateDescriptorHeap(&views, IID_PPV_ARGS(&heap));

	const auto texture = [&](uint32_t tw, uint32_t th, DXGI_FORMAT tf, D3D12_RESOURCE_STATES at, ComPtr<ID3D12Resource>& out) {
		if (SUCCEEDED(hr))
			hr = MakeResource(d, xemfg_standalone::TextureDesc(tw, th, tf, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, at, out);
	};
	constexpr uint64_t bytes = kPlaces * 2u * 4u * sizeof(float);
	for (Kept& k : kept)
	{
		texture(mapWidth, mapHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, kRead, k.motion);
		texture(w, h, f, kRead, k.picture);
		if (SUCCEEDED(hr)) hr = MakeResource(d, xemfg_standalone::BufferDesc(bytes, D3D12_RESOURCE_FLAG_NONE), D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_FLAG_NONE, kTo, k.places);
		if (SUCCEEDED(hr)) hr = MakeResource(d, xemfg_standalone::BufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kCommon, k.grid);
	}
	for (ComPtr<ID3D12Resource>& t : held)
		texture(mapWidth, mapHeight, DXGI_FORMAT_R8G8_UNORM, kRead, t);
	texture(mapWidth, mapHeight, DXGI_FORMAT_R8_UNORM, kRead, wide);
	texture(w, h, f, kWrite, shown);
	const D3D12_COMMAND_LIST_TYPE type = queue->GetDesc().Type;
	for (Slot& s : slots)
	{
		if (SUCCEEDED(hr)) hr = d->CreateCommandAllocator(type, IID_PPV_ARGS(&s.allocator));
		if (SUCCEEDED(hr)) hr = d->CreateCommandList(0u, type, s.allocator.Get(), nullptr, IID_PPV_ARGS(&s.list));
		if (SUCCEEDED(hr)) hr = s.list->Close();
	}
	if (FAILED(hr))
	{
		Stop("Something of Direct3D couldn't be made", hr);
		return false;
	}
	wait.Make(d, queue.Get());
	waitTold = lateTold = false;
	ready = true;
	Log::Info("frame_warp \"state\":\"ready\",\"size\":\"{}x{}\",\"format\":{}", w, h, static_cast<uint32_t>(f));
	return true;
}

bool HostWarp::Take(ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params) noexcept
{
	const bool wanted = Wanted();
	if (!wanted && !active.load(std::memory_order_acquire))
		return false;
	const std::lock_guard lock(mutex);
	if (!chain.load(std::memory_order_acquire))
	{
		if (!context)
			state.store("Restart the game to use it", std::memory_order_release); // XeFG had made its swap chain before
		return false;
	}
	if (failed || !list)
		return false;
	const xefgd_frame_t& now = params.next;
	ID3D12Resource* const picture = now.backBuffer.pResource;
	const uint32_t made = params.numInterpolatedFrames;
	if (!picture || !now.motionVectors.pResource || now.motionVectors.size.x == 0u || now.motionVectors.size.y == 0u || made == 0u)
		return false;
	const D3D12_RESOURCE_DESC desc = picture->GetDesc();
	const auto w = static_cast<uint32_t>(desc.Width);
	const uint32_t h = desc.Height;
	const auto whole = [&](const xefgd_resource_t& r) {
		if (!r.pResource || r.base.x != 0u || r.base.y != 0u || r.size.x != w || r.size.y != h)
			return false;
		const D3D12_RESOURCE_DESC of = r.pResource->GetDesc();
		return of.Width == w && of.Height == h && of.SampleDesc.Count == 1u;
	};
	if (!whole(now.backBuffer))
	{
		state.store("The game's picture doesn't fill its window", std::memory_order_release);
		return false;
	}
	ComPtr<ID3D12Device> d;
	if (FAILED(queue->GetDevice(IID_PPV_ARGS(&d))) || !Prepare(d.Get(), w, h, TypedFormat(desc.Format)))
		return false;
	if (wanted && !starter.joinable())
	{
		// To start a program takes a while, and this is the game's thread
		try
		{
			starter = std::thread([this] {
				const std::filesystem::path exe = Listener();
				if (mouse.Start(exe.c_str(), false))
					listens.store(true, std::memory_order_release);
				else
				{
					Log::Warn("frame_warp \"mouse\":\"failed\",\"error\":{},\"exe\":\"{}\"", mouse.Error(), Log::PathToUtf8(exe));
					deaf.store(true, std::memory_order_release);
				}
			});
		}
		catch (...)
		{
			Stop("The mouse can't be followed", E_FAIL);
			return false;
		}
	}
	active.store(true, std::memory_order_release);

	Pair* const pair = pairs.Begin(Now(), made, now.resetHistory != 0u, fence->GetCompletedValue());
	if (!pair)
		return false;
	pair->fov = VerticalFov(now.projectionMatrix);
	pair->turn = TurnOf(params.prev.viewMatrix, now.viewMatrix);
	const bool believed = doubt == 0u;
	if (!believed)
		--doubt;
	const bool hasScene = believed && whole(now.hudlessColor) && ViewFormat(now.hudlessColor.pResource) == ViewFormat(picture);
	const bool hasInterface = believed && whole(now.uiTexture);
	pair->sure = hasScene || hasInterface;

	const uint32_t slot = pairs.Slot(*pair), views = slot * kTakeViews;
	Kept& k = kept[slot];
	Picture(now.motionVectors.pResource, views);
	Picture(picture, views + 1u);
	const bool hasBefore = whole(params.prev.backBuffer);
	Picture(hasBefore ? params.prev.backBuffer.pResource : nullptr, views + 2u);
	Picture(hasScene ? now.hudlessColor.pResource : nullptr, views + 3u);
	Picture(hasInterface ? now.uiTexture.pResource : nullptr, views + 4u);
	const Planes planes = PlanesOf(now.projectionMatrix);
	begins.store(planes.begin, std::memory_order_relaxed);
	const DepthViews depth = ViewsOfDepth(now.depth);
	const bool measures = Plugin::options.hostWarpWeapon.load(std::memory_order_relaxed) && depth && planes.begin > 0.0;
	const bool deep = Orbits() && depth && planes.begin > 0.0;
	if (measures || deep)
		pair->planes = planes;
	pair->measures = measures;
	pair->deep = deep;
	const double ends = measures ? weapon.Limit() * planes.begin : 0.0;
	weaponEnds.store(ends, std::memory_order_relaxed);
	const Nearer nearer = depth ? NearerThan(ends > 0.0 ? ends : Plugin::options.hostWarpNear.load(std::memory_order_relaxed) / 100.0, planes, reversed) : Nearer{};
	pair->nearby = nearer.scale != 0.0f;
	const bool hasDepth = pair->nearby || measures || deep;
	const auto see = [&](DXGI_FORMAT f, DXGI_FORMAT otherwise, uint32_t view) { View(hasDepth && f != DXGI_FORMAT_UNKNOWN ? now.depth.pResource : nullptr, f != DXGI_FORMAT_UNKNOWN ? f : otherwise, view); };
	see(depth.number, DXGI_FORMAT_R32_FLOAT, views + 5u);
	see(depth.bits, DXGI_FORMAT_R32_UINT, views + 6u);
	device->CreateUnorderedAccessView(k.motion.Get(), nullptr, nullptr, Cpu(views + 7u));
	D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
	u.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
	u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
	u.Buffer.NumElements = kPlaces * 2u;
	device->CreateUnorderedAccessView(k.grid.Get(), nullptr, &u, Cpu(views + 8u));

	struct Constants
	{
		uint32_t size[2], grid[2], picture[2], motionBase[2], motionSize[2];
		float motionScale[2];
		uint32_t hasScene, hasInterface, hasBefore, hasDepth;
		uint32_t depthBase[2], depthSize[2];
		Nearer nearer;
	} c{ { mapWidth, mapHeight }, { kGridX, kGridY }, { w, h }, { now.motionVectors.base.x, now.motionVectors.base.y }, { now.motionVectors.size.x, now.motionVectors.size.y },
		// Times the scale, XeFG's motion is in pixels of the motion's own size
		{ now.motionVectorScale[0] * static_cast<float>(w) / static_cast<float>(now.motionVectors.size.x),
			now.motionVectorScale[1] * static_cast<float>(h) / static_cast<float>(now.motionVectors.size.y) },
		hasScene ? 1u : 0u, hasInterface ? 1u : 0u, hasBefore ? 1u : 0u, hasDepth ? 1u : 0u,
		{ now.depth.base.x, now.depth.base.y }, { now.depth.size.x, now.depth.size.y }, nearer };
	static_assert(sizeof(Constants) == 88u);
	D3D12_RESOURCE_BARRIER b[2] = { Transition(k.motion.Get(), kRead, kWrite), Transition(k.grid.Get(), kCommon, kWrite) };
	list->ResourceBarrier(2u, b);
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(takeRoot.Get());
	list->SetPipelineState(takePso.Get());
	list->SetComputeRoot32BitConstants(0u, sizeof(c) / 4u, &c, 0u);
	list->SetComputeRootDescriptorTable(1u, Gpu(views));
	list->Dispatch((mapWidth + 7u) / 8u, (mapHeight + 7u) / 8u, 1u);
	b[0] = Transition(k.motion.Get(), kWrite, kRead);
	b[1] = Transition(k.grid.Get(), kWrite, kFrom);
	list->ResourceBarrier(2u, b);
	list->CopyBufferRegion(k.places.Get(), 0u, k.grid.Get(), 0u, kPlaces * 2u * 4u * sizeof(float));
	b[0] = Transition(k.grid.Get(), kFrom, kCommon);
	list->ResourceBarrier(1u, b);

	if (deep)
	{
		const uint32_t at = views + 9u + kCopyViews;
		const Nearer near_ = NearnessOf(planes, reversed);
		const struct
		{
			uint32_t size[2], depthBase[2], depthSize[2];
			Nearer toNear;
		} n{ { mapWidth, mapHeight }, { now.depth.base.x, now.depth.base.y }, { now.depth.size.x, now.depth.size.y }, near_ };
		static_assert(sizeof(n) == 32u);
		see(depth.number, DXGI_FORMAT_R32_FLOAT, at);
		see(depth.bits, DXGI_FORMAT_R32_UINT, at + 1u);
		device->CreateUnorderedAccessView(k.deep.Get(), nullptr, nullptr, Cpu(at + 2u));
		b[0] = Transition(k.deep.Get(), kRead, kWrite);
		list->ResourceBarrier(1u, b);
		list->SetComputeRootSignature(nearRoot.Get());
		list->SetPipelineState(nearPso.Get());
		list->SetComputeRoot32BitConstants(0u, sizeof(n) / 4u, &n, 0u);
		list->SetComputeRootDescriptorTable(1u, Gpu(at));
		list->Dispatch((mapWidth + 7u) / 8u, (mapHeight + 7u) / 8u, 1u);
		std::swap(b[0].Transition.StateBefore, b[0].Transition.StateAfter);
		list->ResourceBarrier(1u, b);
	}

	// The picture, for what is past the edges of the frames around it: with nothing to turn, the shader that draws them only copies
	k.bare = hasScene;
	const uint32_t copy = views + 9u;
	Picture(hasScene ? now.hudlessColor.pResource : picture, copy);
	for (uint32_t i = 1u; i < 4u; ++i)
		Picture(nullptr, copy + i);
	device->CreateUnorderedAccessView(k.picture.Get(), nullptr, nullptr, Cpu(copy + 4u));
	const PictureConstants still = ConstantsOf(w, h, 1.0, {}, {}, 1.0, 0, 0);
	b[0] = Transition(k.picture.Get(), kRead, kWrite);
	list->ResourceBarrier(1u, b);
	list->SetComputeRootSignature(drawRoot.Get());
	list->SetPipelineState(drawPso.Get());
	list->SetComputeRoot32BitConstants(0u, sizeof(still) / 4u, &still, 0u);
	list->SetComputeRootDescriptorTable(1u, Gpu(copy));
	list->Dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1u);
	std::swap(b[0].Transition.StateBefore, b[0].Transition.StateAfter);
	list->ResourceBarrier(1u, b);
	return true;
}

void HostWarp::Pause() noexcept
{
	const std::lock_guard lock(mutex);
	pairs.Break();
}

void HostWarp::Observe(const Pair& p, const Turn& turn) noexcept
{
	if (p.id <= observed)
		return;
	observed = p.id;
	if (p.before == 0 || p.before >= p.at)
		look.Break();
	else if (lens.Settled())
		look.Observe(p.before, p.at, lens.OfHand(turn));
}

// How the view turned, from the motion that the graphics card is through with
void HostWarp::Read(Pair& p) noexcept
{
	p.read = true;
	Kept& k = kept[pairs.Slot(p)];
	const float* data = nullptr;
	const D3D12_RANGE all{ 0u, kPlaces * 2u * 4u * sizeof(float) }, nothing{};
	if (FAILED(k.places->Map(0u, &all, reinterpret_cast<void**>(const_cast<float**>(&data)))) || !data)
		return;
	std::array<MotionSample, kPlaces> samples{};
	std::array<float, kPlaces> stands{};
	std::array<Light, kPlaces> light{};
	std::array<float, kPlaces> nearness{}, looks{}; // for Weapon and Orbit
	uint32_t covered = 0u;
	for (uint32_t i = 0u; i < kPlaces; ++i)
	{
		// The texel that HostWarpTake.hlsl took
		const uint32_t x = ((i % kGridX) * 2u + 1u) * mapWidth / (kGridX * 2u), y = ((i / kGridX) * 2u + 1u) * mapHeight / (kGridY * 2u);
		samples[i] = { (static_cast<float>(x) + 0.5f) / static_cast<float>(mapWidth) * static_cast<float>(width) - static_cast<float>(width) * 0.5f,
			(static_cast<float>(y) + 0.5f) / static_cast<float>(mapHeight) * static_cast<float>(height) - static_cast<float>(height) * 0.5f, data[i * 4u], data[i * 4u + 1u] };
		covered += data[i * 4u + 2u] > 0.5f && data[i * 4u + 3u] >= 0.0f;
		stands[i] = data[i * 4u + 3u] > 0.0f ? data[i * 4u + 2u] : -1.0f; // the interface and what is near are known by themselves
		if (data[i * 4u + 3u] >= 0.0f && (!p.sure || data[i * 4u + 2u] < 0.5f))
			light[i] = { data[(kPlaces + i) * 4u], data[(kPlaces + i) * 4u + 1u] };
		const bool interface_ = p.sure && data[i * 4u + 2u] > 0.5f && data[i * 4u + 3u] == 0.0f; // its depth is the scene's
		nearness[i] = interface_ ? -1.0f : static_cast<float>(NearAt(data[(kPlaces + i) * 4u + 2u], p.planes, reversed));
		looks[i] = data[(kPlaces + i) * 4u + 3u]; // also where it's held already for being near
	}
	k.places->Unmap(0u, &nothing);
	if (p.sure && covered * 2u > kPlaces)
		doubt = 600u; // an interface over more than half of the picture: a menu, or the picture without it has other colors
	Turn turn = p.before != 0 ? lens.Observe(samples, kPlaces, height, p.fov) : Turn{};
	if (p.deep && std::fabs(p.planes.begin - orbitBegin) > orbitBegin * 0.01)
	{
		orbit = {};
		orbitBegin = p.planes.begin;
	}
	if (p.deep && p.before != 0)
	{
		turn = orbit.Observe(samples, nearness, turn, lens.Away(height), height / 1080.0);
		if (orbit.Known() && !orbitTold)
		{
			orbitTold = true;
			Log::Info("frame_warp \"orbit\":\"found\",\"right\":{:.3g},\"down\":{:.3g},\"ahead\":{:.3g}", orbit.About().x * orbitBegin, orbit.About().y * orbitBegin, orbit.About().z * orbitBegin);
		}
	}
	const Way about = p.deep ? orbit.About() : Way{};
	orbitAhead.store(about.z * orbitBegin, std::memory_order_relaxed);
	const bool trusted = p.turn.known && camera.Trusted();
	camera.Compare(p.turn, turn);
	if (!trusted)
		p.turn = turn;
	Observe(p, p.turn);
	const Way way = about.Any() ? WayOf(Rotation(p.turn), about) : Way{};
	rim.Observe(samples, light, p.turn, width, height, lens.Away(height), nearness.data(), way);
	figure.Learn(samples, stands.data(), p.turn, lens.Away(height), nearness.data(), way);
	if (p.measures && !about.Any())
		weapon.Observe(samples, nearness, looks.data(), p.turn, figure.Sway(), lens.Away(height));
}

// What stands still on the screen. learn: how the view turned to the pair's newer picture is known
void HostWarp::Hold(ID3D12GraphicsCommandList* list, uint32_t at, Pair& p, bool learn) noexcept
{
	struct Constants
	{
		uint32_t size[2];
		float picture[2];
		float turn[4];
		float focal;
		uint32_t learn, fresh, nearby;
		std::array<uint32_t, 36u> cells;
		Nearer nearer; // of a depth beside the motion, which is the standalone's way
		float sway[2];
		float around[4];
	} c{ { mapWidth, mapHeight }, { static_cast<float>(width), static_cast<float>(height) }, {}, static_cast<float>(lens.Away(height)), learn ? 1u : 0u, fresh ? 1u : 0u, p.nearby ? 1u : 0u, figure.Packed(), {},
		{ static_cast<float>(figure.Sway().x), static_cast<float>(figure.Sway().y) }, {} };
	static_assert(sizeof(Constants) == 224u);
	Turning(learn ? p.turn : Turn{}, c.turn);
	const Way about = p.deep ? orbit.About() : Way{};
	const bool around = about.Any();
	if (around)
	{
		const Way way = WayOf(Rotation(learn ? p.turn : Turn{}), about);
		c.around[0] = static_cast<float>(way.x);
		c.around[1] = static_cast<float>(way.y);
		c.around[2] = static_cast<float>(way.z);
	}
	ID3D12Resource* const before = held[turns % 2u].Get();
	ID3D12Resource* const now = held[++turns % 2u].Get();
	device->CreateShaderResourceView(kept[pairs.Slot(p)].motion.Get(), nullptr, Cpu(at));
	device->CreateShaderResourceView(before, nullptr, Cpu(at + 1u));
	View(around ? kept[pairs.Slot(p)].deep.Get() : nullptr, around ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R32_FLOAT, at + 2u);
	device->CreateUnorderedAccessView(now, nullptr, nullptr, Cpu(at + 3u));
	device->CreateUnorderedAccessView(wide.Get(), nullptr, nullptr, Cpu(at + 4u));
	D3D12_RESOURCE_BARRIER b[2] = { Transition(now, kRead, kWrite), Transition(wide.Get(), kRead, kWrite) };
	list->ResourceBarrier(2u, b);
	list->SetComputeRootSignature(around ? aroundRoot.Get() : holdRoot.Get());
	list->SetPipelineState(around ? aroundPso.Get() : holdPso.Get());
	list->SetComputeRoot32BitConstants(0u, around ? sizeof(c) / 4u : 52u, &c, 0u);
	list->SetComputeRootDescriptorTable(1u, Gpu(at));
	list->Dispatch((mapWidth + 7u) / 8u, (mapHeight + 7u) / 8u, 1u);
	for (D3D12_RESOURCE_BARRIER& x : b)
		std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
	list->ResourceBarrier(2u, b);
	fresh = false;
	p.held |= learn;
	certain = p.id;
}

// Whether what was seen before is wanted, and there is room for it
bool HostWarp::Remembers() noexcept
{
	if (!Plugin::options.hostWarpMemory.load(std::memory_order_relaxed) || cantRemember)
	{
		seen.Forget();
		return false;
	}
	if (before)
		return true;
	HRESULT hr = xemfg_standalone::MakeRootSignature(device.Get(), 22u, 2u, 1u, keepRoot);
	if (SUCCEEDED(hr)) hr = xemfg_standalone::MakeRootSignature(device.Get(), sizeof(RecallConstants) / 4u, 5u, 1u, recallRoot);
	const auto pipeline = [&](const void* code, size_t bytes, ID3D12RootSignature* root, ComPtr<ID3D12PipelineState>& out) {
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root;
		p.CS = { code, bytes };
		if (SUCCEEDED(hr)) hr = stack_room::ComputePipeline(device, &p, IID_PPV_ARGS(&out));
	};
	pipeline(g_XemfgHostWarpKeep, sizeof(g_XemfgHostWarpKeep), keepRoot.Get(), keepPso);
	pipeline(g_XemfgHostWarpRecall, sizeof(g_XemfgHostWarpRecall), recallRoot.Get(), recallPso);
	if (SUCCEEDED(hr))
		hr = MakeResource(device.Get(), xemfg_standalone::TextureDesc(SeenBefore::kSide, SeenBefore::kSide, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kRead, before);
	if (FAILED(hr))
	{
		cantRemember = true;
		before.Reset();
		Log::Warn("frame_warp \"memory\":\"failed\",\"hr\":\"0x{:08X}\"", static_cast<uint32_t>(hr));
		return false;
	}
	Log::Info("frame_warp \"memory\":\"ready\",\"megabytes\":{}", (uint64_t{ SeenBefore::kSide } * SeenBefore::kSide * 8u) >> 20);
	return true;
}

// Whether what the camera goes around is wanted, and there is room for it
bool HostWarp::Orbits() noexcept
{
	if (!Plugin::options.hostWarpOrbit.load(std::memory_order_relaxed) || cantOrbit)
		return false;
	if (orbitPso)
		return true;
	HRESULT hr = xemfg_standalone::MakeRootSignature(device.Get(), 8u, 2u, 1u, nearRoot);
	if (SUCCEEDED(hr)) hr = xemfg_standalone::MakeRootSignature(device.Get(), 56u, 3u, 2u, aroundRoot);
	if (SUCCEEDED(hr)) hr = xemfg_standalone::MakeRootSignature(device.Get(), sizeof(OrbitConstants) / 4u, 5u, 1u, orbitRoot);
	const auto pipeline = [&](const void* code, size_t bytes, ID3D12RootSignature* root, ComPtr<ID3D12PipelineState>& out) {
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		p.pRootSignature = root;
		p.CS = { code, bytes };
		if (SUCCEEDED(hr)) hr = stack_room::ComputePipeline(device, &p, IID_PPV_ARGS(&out));
	};
	for (Kept& k : kept)
		if (SUCCEEDED(hr))
			hr = MakeResource(device.Get(), xemfg_standalone::TextureDesc(mapWidth, mapHeight, DXGI_FORMAT_R16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_NONE, kRead, k.deep);
	pipeline(g_XemfgHostWarpNear, sizeof(g_XemfgHostWarpNear), nearRoot.Get(), nearPso);
	pipeline(g_XemfgHostWarpHold, sizeof(g_XemfgHostWarpHold), aroundRoot.Get(), aroundPso);
	pipeline(g_XemfgHostWarpOrbit, sizeof(g_XemfgHostWarpOrbit), orbitRoot.Get(), orbitPso);
	if (FAILED(hr))
	{
		cantOrbit = true;
		orbitPso.Reset();
		Log::Warn("frame_warp \"orbit\":\"failed\",\"hr\":\"0x{:08X}\"", static_cast<uint32_t>(hr));
		return false;
	}
	return true;
}

// The pair's newer picture goes into the scene by direction. `wide` has what is held in it
void HostWarp::Keep(ID3D12GraphicsCommandList* list, uint32_t at, const Pair& p) noexcept
{
	struct Constants
	{
		float size[2], focal, side, view[3][4], rim[3], stamp;
		uint32_t tile[2];
	} c{ { static_cast<float>(width), static_cast<float>(height) }, static_cast<float>(lens.Away(height)), static_cast<float>(SeenBefore::kSide), {}, { static_cast<float>(rim.First()), static_cast<float>(rim.Second()), static_cast<float>(rim.Third()) }, 0.0f, {} };
	static_assert(sizeof(Constants) == 88u);
	const Rotation to = Inverse(seen.View());
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			c.view[i][j] = static_cast<float>(to.m[i][j]);
	Picture(kept[pairs.Slot(p)].picture.Get(), at);
	device->CreateShaderResourceView(wide.Get(), nullptr, Cpu(at + 1u));
	device->CreateUnorderedAccessView(before.Get(), nullptr, nullptr, Cpu(at + 2u));
	D3D12_RESOURCE_BARRIER b = Transition(before.Get(), kRead, kWrite);
	list->ResourceBarrier(1u, &b);
	list->SetComputeRootSignature(keepRoot.Get());
	list->SetPipelineState(keepPso.Get());
	list->SetComputeRootDescriptorTable(1u, Gpu(at));
	if (seen.Empties())
	{
		list->SetComputeRoot32BitConstants(0u, sizeof(c) / 4u, &c, 0u); // a stamp of 0
		list->Dispatch(SeenBefore::kSide / 8u, SeenBefore::kSide / 8u, 1u);
		D3D12_RESOURCE_BARRIER between{};
		between.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		between.UAV.pResource = before.Get();
		list->ResourceBarrier(1u, &between);
	}
	c.stamp = static_cast<float>(seen.Stamp());
	list->SetComputeRoot32BitConstants(0u, sizeof(c) / 4u, &c, 0u);
	const auto tiles = seen.Tiles(width, height, lens.Away(height));
	for (uint32_t y = 0u; y < SeenBefore::kTiles; ++y)
		for (uint32_t x = 0u; x < SeenBefore::kTiles; ++x)
			if (tiles[y] >> x & 1u)
			{
				const uint32_t tile[2] = { x * SeenBefore::kTile, y * SeenBefore::kTile };
				list->SetComputeRoot32BitConstants(0u, 2u, tile, 20u);
				list->Dispatch(SeenBefore::kTile / 8u, SeenBefore::kTile / 8u, 1u);
			}
	std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
	list->ResourceBarrier(1u, &b);
	seen.Took();
}

// Whether the graphics card is to take the turn right before it uses it, and can (LateTurn.h)
bool HostWarp::Latches() noexcept
{
	if (!Plugin::options.hostWarpLate.load(std::memory_order_relaxed) || cantLatch)
		return false;
	HRESULT hr = S_OK;
	const auto pipeline = [&](const void* code, size_t bytes, uint32_t views, ComPtr<ID3D12RootSignature>& root, ComPtr<ID3D12PipelineState>& out) {
		if (out || FAILED(hr))
			return;
		D3D12_COMPUTE_PIPELINE_STATE_DESC p{};
		hr = xemfg_standalone::MakeRootSignature(device.Get(), 0u, views, 1u, root);
		p.pRootSignature = root.Get();
		p.CS = { code, bytes };
		if (SUCCEEDED(hr)) hr = stack_room::ComputePipeline(device, &p, IID_PPV_ARGS(&out));
	};
	const bool had = late.Made();
	if (!had)
		hr = late.Make(device.Get());
	pipeline(g_XemfgHostWarpDraw, sizeof(g_XemfgHostWarpDraw), 4u, lateDrawRoot, lateDrawPso);
	if (recallPso)
		pipeline(g_XemfgHostWarpRecall, sizeof(g_XemfgHostWarpRecall), 5u, lateRecallRoot, lateRecallPso);
	if (orbitPso)
		pipeline(g_XemfgHostWarpOrbit, sizeof(g_XemfgHostWarpOrbit), 5u, lateOrbitRoot, lateOrbitPso);
	if (FAILED(hr))
	{
		cantLatch = true;
		Log::Warn("frame_warp \"late\":\"failed\",\"hr\":\"0x{:08X}\"", static_cast<uint32_t>(hr));
		return false;
	}
	if (!had)
		Log::Info("frame_warp \"late\":\"ready\"");
	return true;
}

// What a frame lacks by now, as far as it is turned
Turn HostWarp::Lacks(const Pair& p, double share, double part, int64_t now) const noexcept
{
	WarpLimits limits;
	limits.strength = part;
	const Turn missing = TestTurn() != 0.0 ? Turn{ TestTurn(), 0.0, true } : observed == p.id ? look.Missing(share, now) : look.Ahead(p.before, p.at, share, now);
	limits.most = MostOf(missing, Plugin::options.hostWarpMost.load(std::memory_order_relaxed), width, height, focal);
	return lens.OfView(Limited(missing, limits), p.turn, share);
}

// From LateTurn's thread. A lock that another one has isn't waited for: the next time is soon
void HostWarp::Again() noexcept
{
	const std::unique_lock lock(mutex, std::try_to_lock);
	if (!lock.owns_lock() || !follow.is)
		return;
	if (listens.load(std::memory_order_acquire))
		mouse.Read(look.mouse, look.stick);
	const int64_t now = Now();
	const Turn turn = Lacks(follow.pair, follow.share, follow.part, now);
	if (!turn.known)
		return;
	Turning(turn, follow.constants.picture.turn);
	if (follow.around)
	{
		const OrbitConstants o = OrbitOf(follow.constants.picture, turn, follow.pair.turn, follow.share, follow.about);
		late.Put(&o, sizeof(o), turn, now);
	}
	else
		late.Put(&follow.constants, follow.bytes, turn, now);
}

void HostWarp::Draw(ID3D12GraphicsCommandList* list, uint32_t at, ID3D12Resource* buffer, const Pair& p, const Pair* older, double share, double part, bool latches, int64_t now) noexcept
{
	const auto has = [&](const Pair& pair) { return kept[pairs.Slot(pair)].bare ? 2 : 1; };
	PictureConstants c = ConstantsOf(width, height, focal, last, p.turn, share, has(p), older ? has(*older) : 0);
	c.rim[0] = static_cast<float>(rim.First());
	c.rim[1] = static_cast<float>(rim.Second());
	c.rim[2] = static_cast<float>(rim.Third());
	const Way about = p.deep && orbitPso ? orbit.About() : Way{};
	const bool around = about.Any();
	const OrbitConstants o = around ? OrbitOf(c, last, p.turn, share, about) : OrbitConstants{};
	// What was seen by direction is somewhere else for a camera that has moved
	const SeenBefore::Has before_ = before && !around ? seen.Of(p.id, Back(ToNewer(p.turn, share), 1.0), width, height, focal, { c.beyond[0], c.beyond[1], c.beyond[2], c.beyond[3] }) : SeenBefore::Has{};
	const bool recalls = before_.to != 0;
	RecallConstants r{ c, {} };
	if (recalls)
	{
		const Beyond& b = before_.beyond;
		const double beyond[4] = { b.left, b.top, b.right, b.bottom };
		for (int i = 0; i < 4; ++i)
			r.picture.beyond[i] = static_cast<float>(beyond[i]);
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
				r.view[i][j] = static_cast<float>(before_.view.m[i][j]);
		r.view[0][3] = static_cast<float>(before_.from);
		r.view[1][3] = static_cast<float>(before_.to);
	}
	Picture(buffer, at);
	device->CreateShaderResourceView(wide.Get(), nullptr, Cpu(at + 1u));
	Picture(kept[pairs.Slot(p)].picture.Get(), at + 2u);
	Picture(older ? kept[pairs.Slot(*older)].picture.Get() : nullptr, at + 3u);
	if (recalls)
		device->CreateShaderResourceView(before.Get(), nullptr, Cpu(at + 4u));
	if (around)
		device->CreateShaderResourceView(kept[pairs.Slot(p)].deep.Get(), nullptr, Cpu(at + 4u));
	device->CreateUnorderedAccessView(shown.Get(), nullptr, nullptr, Cpu(at + (recalls || around ? 5u : 4u)));
	D3D12_RESOURCE_BARRIER b[2] = { Transition(buffer, kCommon, kRead), {} };
	list->ResourceBarrier(1u, b);
	const uint32_t bytes = static_cast<uint32_t>(around ? sizeof(o) : recalls ? sizeof(r) : sizeof(c));
	const void* const constants = around ? static_cast<const void*>(&o) : &r;
	const D3D12_GPU_VIRTUAL_ADDRESS taken = latches ? late.Take(list, next, constants, bytes, last, now) : 0u;
	if (latches)
	{
		follow = { true, around, p, share, part, about, r, bytes };
		list->SetComputeRootSignature(around ? lateOrbitRoot.Get() : recalls ? lateRecallRoot.Get() : lateDrawRoot.Get());
		list->SetPipelineState(around ? lateOrbitPso.Get() : recalls ? lateRecallPso.Get() : lateDrawPso.Get());
		list->SetComputeRootConstantBufferView(0u, taken);
	}
	else
	{
		list->SetComputeRootSignature(around ? orbitRoot.Get() : recalls ? recallRoot.Get() : drawRoot.Get());
		list->SetPipelineState(around ? orbitPso.Get() : recalls ? recallPso.Get() : drawPso.Get());
		list->SetComputeRoot32BitConstants(0u, bytes / 4u, constants, 0u);
	}
	list->SetComputeRootDescriptorTable(1u, Gpu(at));
	list->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
	b[0] = Transition(buffer, kRead, kTo);
	b[1] = Transition(shown.Get(), kWrite, kFrom);
	list->ResourceBarrier(2u, b);
	list->CopyResource(buffer, shown.Get());
	b[0] = Transition(buffer, kTo, kCommon);
	b[1] = Transition(shown.Get(), kFrom, kWrite);
	list->ResourceBarrier(2u, b);
}

void HostWarp::BeforePresent(From from, uint64_t place) noexcept
{
	// It is XeFG that is about to use the swap chain, so it's there. Its buffers are let go of at once: with a reference left it can't be resized
	IDXGISwapChain3* const made = chain.load(std::memory_order_acquire);
	ComPtr<ID3D12Resource> buffer;
	if (!made || FAILED(made->GetBuffer(made->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&buffer))))
		return;
	const D3D12_RESOURCE_DESC desc = buffer->GetDesc();

	const std::lock_guard lock(mutex);
	follow.is = false; // what comes now changes what it goes by
	late.Rest();
	if (failed || !ready || desc.Width != width || desc.Height != height || TypedFormat(desc.Format) != format)
		return;
	const int64_t now = Now();
	const uint64_t done = fence->GetCompletedValue();
	if (done == UINT64_MAX) // the device is lost
	{
		Stop("The graphics device was lost", device->GetDeviceRemovedReason());
		return;
	}
	wait.Read(queue.Get(), done);
	if (!waitTold && turned >= 600u && wait.Usual() >= 0.0)
	{
		waitTold = true;
		Log::Info("frame_warp \"queue_wait_ms\":{:.2f},\"one_in_ten_ms\":{:.2f}", wait.Usual(), wait.Most());
	}
	late.Read(done);
	if (!lateTold && late.Usual() >= 0.0)
	{
		lateTold = true;
		Log::Info("frame_warp \"late_newer_ms\":{:.2f},\"one_in_ten_ms\":{:.2f}", late.Usual(), late.Most());
	}
	const bool hears = listens.load(std::memory_order_acquire);
	if (hears)
		mouse.Read(look.mouse, look.stick);
	Pair* learn = nullptr;
	const bool remembers = Remembers(), latches = Wanted() && Latches();
	const auto goOn = [&](const Pair& p) {
		if (remembers)
			seen.Next(p.id, p.before != 0 && p.before < p.at, p.turn, p.at, TicksPerSecond());
	};
	while (Pair* const p = pairs.Readable(done))
	{
		Read(*p);
		goOn(*p);
		if (p->turn.known && !p->held)
			learn = p;
	}
	const Pairs::Frame frame = pairs.Show(from, place, now);
	if (frame.pair)
	{
		nextCamera.Shows(frame.pair->at, now, static_cast<double>(TicksPerSecond()) / 1000.0);
		if (nextCamera.Frames() == 1200u)
			Log::Info("frame_warp \"next_camera\":{:.2f},\"ms_before\":{:.2f},\"one_in_ten_ms\":{:.2f}", nextCamera.Share(), nextCamera.Lead().Usual(), nextCamera.Lead().Most());
	}
	if (frame.pair && !frame.pair->read && frame.pair->turn.known && camera.Trusted())
	{
		Observe(*frame.pair, frame.pair->turn); // the game's camera is known at once
		goOn(*frame.pair);
		if (!learn && !frame.pair->held)
			learn = frame.pair;
	}

	const double ms = drawnAt != 0 ? static_cast<double>(now - drawnAt) * 1000.0 / static_cast<double>(TicksPerSecond()) : 0.0;
	drawnAt = now;
	const char* const resting = TestTurn() != 0.0 ? nullptr : Resting(window);
	const bool known = look.Ready() || TestTurn() != 0.0, heard = hears && mouse.Listening();
	const double part = fade.Next(Wanted() && !resting && known && frame.pair, ms);
	last = {};
	if (part > 0.0 && frame.pair)
	{
		focal = lens.Away(height);
		last = Lacks(*frame.pair, frame.share, part, now);
	}
	state.store(heard ? (!known ? "Move the mouse or the right stick in the game: it is being found out how the view follows it" : resting ? resting : look.ByStick() ? "The frames are turned with the right stick" : "The frames are turned with the mouse") :
		deaf.load(std::memory_order_acquire) || (hears && mouse.Error() != 0u) ? "The mouse can't be followed: XeMFG-Host.exe has to be beside this dll or in the folder \"standalone\"" : "Starting", std::memory_order_release);
	if (known && !told)
	{
		told = true;
		Log::Info("frame_warp \"state\":\"knows\",\"by\":\"{}\",\"mouse_age_ms\":{:.1f},\"glide_ms\":{:.0f},\"per_count\":{:.6f},\"camera\":{},\"every_report\":{},\"fov\":{:.1f},\"told\":{},\"seen\":{},\"down\":{:.0f}", look.ByStick() ? "stick" : "mouse",
			look.AgeSeconds() * 1000.0, look.GlideSeconds() * 1000.0, look.PerCount(), camera.Trusted(), !mouse.InSums(),
			lens.Fov() * 180.0 / 3.14159265, frame.pair && frame.pair->fov > 0.0, lens.Known(), lens.Down() * 180.0 / 3.14159265);
	}

	const bool draws = last.known && std::hypot(last.right, last.down) * focal >= 0.02;
	// The interface may have changed since, and is known from the picture alone where the game tells
	Pair* const sure = draws && frame.pair->sure && frame.pair != learn && certain != frame.pair->id ? frame.pair : nullptr;
	Slot& s = slots[next];
	if ((draws || learn) && s.through <= done)
	{
		if (FAILED(s.allocator->Reset()) || FAILED(s.list->Reset(s.allocator.Get(), nullptr)))
		{
			Stop("A command list couldn't be begun", device->GetDeviceRemovedReason());
			return;
		}
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		s.list->SetDescriptorHeaps(1u, heaps);
		const uint32_t views = Pairs::kKept * kTakeViews + next * kListViews;
		if (learn)
			Hold(s.list.Get(), views, *learn, true);
		if (learn && remembers && !(learn->deep && orbit.Known()) && seen.Wants(learn->id))
			Keep(s.list.Get(), views + 2u * kHoldViews + kDrawViews, *learn);
		if (sure)
			Hold(s.list.Get(), views + kHoldViews, *sure, false);
		Pair* const older = draws ? pairs.Before(*frame.pair) : nullptr;
		if (draws)
		{
			wait.Begin(s.list.Get(), next);
			Draw(s.list.Get(), views + 2u * kHoldViews, buffer.Get(), *frame.pair, older, frame.share, part, latches, now);
			++turned;
		}
		if (FAILED(s.list->Close()))
		{
			Stop("A command list couldn't be closed", device->GetDeviceRemovedReason());
			return;
		}
		ID3D12CommandList* lists[] = { s.list.Get() };
		if (draws)
			wait.Sent(next, signalled + 1u);
		queue->ExecuteCommandLists(1u, lists);
		s.through = signalled + 1u;
		for (Pair* const p : { learn, sure })
			if (p)
				p->through = s.through; // its motion is still being read
		if (draws)
			frame.pair->drawn = s.through;
		if (older)
			older->drawn = s.through;
		next = (next + 1u) % kLists;
	}
	if (SUCCEEDED(queue->Signal(fence.Get(), signalled + 1u)))
	{
		pairs.Signalled(++signalled);
		if (follow.is)
			late.Follow(fence.Get(), signalled);
	}
	if (!Wanted() && part <= 0.0)
	{
		active.store(false, std::memory_order_release);
		state.store(nullptr, std::memory_order_release);
		pairs.Break();
		if (starter.joinable())
			starter.join();
		if (listens.exchange(false, std::memory_order_acq_rel))
			mouse.Stop();
		deaf.store(false, std::memory_order_release);
	}
}
} // namespace

bool Wanted() noexcept { return Plugin::options.hostFrameWarp.load(std::memory_order_relaxed); }
void Attach(const void* context, IDXGISwapChain* swapChain, ID3D12CommandQueue* queue, bool depthReversed) noexcept { The().Attach(context, swapChain, queue, depthReversed); }
void Detach(const void* context) noexcept { The().Detach(context); }
bool Take(ID3D12GraphicsCommandList* list, const xefgd_exec_params_t& params) noexcept { return The().Take(list, params); }
void Told(uint32_t frame) noexcept
{
	if (The().active.load(std::memory_order_acquire))
		The().nextCamera.Told(frame, Now());
}
void Pause() noexcept { The().Pause(); }
bool Active() noexcept { return The().active.load(std::memory_order_acquire); }
void BeforePresent(From from, uint64_t place) noexcept { The().BeforePresent(from, place); }
const char* State() noexcept { return The().state.load(std::memory_order_acquire); }
double Begins() noexcept { return The().begins.load(std::memory_order_relaxed); }
double WeaponEnds() noexcept { return The().weaponEnds.load(std::memory_order_relaxed); }
double OrbitAhead() noexcept { return The().orbitAhead.load(std::memory_order_relaxed); }
double QueueWaitMs(bool oneInTen) noexcept { return oneInTen ? The().wait.Most() : The().wait.Usual(); }
double LateMs(bool oneInTen) noexcept { return oneInTen ? The().late.Most() : The().late.Usual(); }

} // namespace xemfg_warp::host
