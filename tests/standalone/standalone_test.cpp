// SPDX-License-Identifier: GPL-3.0-or-later
//
// A small game without frame generation, with the standalone in it: a bar moves over a dark picture, at uneven frame times. WARP does the
// drawing, the host's test generator the frames (XEMFG_STANDALONE_TEST=1), so no GPU and no libxess_fg.dll is needed. What it proves is the
// way there and back: hooks, shared textures, the host in the game or in its own process, the pacer, the surface over the window, the menu.
//
// Windows' own WARP can crash in its shader compiler on the optical flow (OptiScaler-F5's nr_flow_motion_fill_gpu.cpp saw it too), so a
// newer one is used when there is one: warp\x64 and warp\win32 beside this, from the NuGet package Microsoft.Direct3D.WARP.
//
//   standalone_test64.exe <d3d8|d3d9|d3d9ex|d3d10|d3d10interface|d3d11|d3d12|opengl|openglinterface> [seconds]      next to the standalone's files
//   standalone_test64.exe <d3d11scene|d3d12scene>                               the search for a game's depth and motion vectors
//   UnityUpscalerBridge-test.exe <unity11|unity12>                               a game that calls for DLSS as that bridge does: a copy of the same program
//
// Each check says passed, failed or not run. The exit code is the number of failed ones. Without a GPU, Direct3D 9 is Windows' own on top of
// Direct3D 12 and OpenGL is Windows' own of version 1.1, which has no shared textures.

#include <Windows.h>
#include <GL/gl.h>
#include <d3d10_1.h>
#include <d3d11_1.h>
#include <d3d12.h>
#include <d3d9.h>
#include <d3d9on12.h>
#include <dxgi1_6.h>
#include <DbgHelp.h>
#include <wrl/client.h>
#if defined(_M_X64) && __has_include(<vulkan/vulkan.h>)
#define VULKAN_GAME
#define VK_NO_PROTOTYPES
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#endif

#include "../../src/NGX.h"
#include "../../src/standalone/front/Direct3D8.h"
#include "../../src/standalone/scene/KnownTaa.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <tuple>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
int gFailed = 0;
void Check(const char* name, bool ok, const std::string& detail = {})
{
	std::printf("%-58s %s%s%s\n", name, ok ? "passed" : "FAILED", detail.empty() ? "" : ": ", detail.c_str());
	std::fflush(stdout);
	if (!ok)
		++gFailed;
}
void NotRun(const char* name, const std::string& why)
{
	std::printf("%-58s not run: %s\n", name, why.c_str());
	std::fflush(stdout);
}

// Where it crashed. The host is in this process in 64 bits
LONG WINAPI Crash(EXCEPTION_POINTERS* e)
{
	const HANDLE process = GetCurrentProcess();
	std::printf("CRASH: 0x%08lx at %p, %s %p, thread %lu\n", e->ExceptionRecord->ExceptionCode, e->ExceptionRecord->ExceptionAddress,
		e->ExceptionRecord->NumberParameters >= 2 && e->ExceptionRecord->ExceptionInformation[0] ? "writing" : "reading",
		reinterpret_cast<void*>(e->ExceptionRecord->NumberParameters >= 2 ? e->ExceptionRecord->ExceptionInformation[1] : 0u), GetCurrentThreadId());
	std::fflush(stdout); // should the rest crash, too
	SymSetOptions(SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
	SymInitialize(process, nullptr, TRUE);
	CONTEXT context = *e->ContextRecord;
	STACKFRAME64 frame{};
	frame.AddrPC.Mode = frame.AddrFrame.Mode = frame.AddrStack.Mode = AddrModeFlat;
#ifdef _M_X64
	const DWORD machine = IMAGE_FILE_MACHINE_AMD64;
	frame.AddrPC.Offset = context.Rip;
	frame.AddrFrame.Offset = context.Rbp;
	frame.AddrStack.Offset = context.Rsp;
#else
	const DWORD machine = IMAGE_FILE_MACHINE_I386;
	frame.AddrPC.Offset = context.Eip;
	frame.AddrFrame.Offset = context.Ebp;
	frame.AddrStack.Offset = context.Esp;
#endif
	for (int i = 0; i < 40 && StackWalk64(machine, process, GetCurrentThread(), &frame, &context, nullptr, SymFunctionTableAccess64, SymGetModuleBase64, nullptr) && frame.AddrPC.Offset; ++i)
	{
		HMODULE module = nullptr;
		char name[MAX_PATH] = "?";
		GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCSTR>(static_cast<uintptr_t>(frame.AddrPC.Offset)), &module);
		if (module)
			GetModuleFileNameA(module, name, MAX_PATH);
		const char* leaf = std::strrchr(name, '\\');
		alignas(SYMBOL_INFO) char storage[sizeof(SYMBOL_INFO) + 256]{};
		auto* symbol = reinterpret_cast<SYMBOL_INFO*>(storage);
		symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
		symbol->MaxNameLen = 255;
		DWORD64 off = 0;
		IMAGEHLP_LINE64 line{};
		line.SizeOfStruct = sizeof(line);
		DWORD column = 0;
		const bool named = SymFromAddr(process, frame.AddrPC.Offset, &off, symbol) != FALSE, lined = SymGetLineFromAddr64(process, frame.AddrPC.Offset, &column, &line) != FALSE;
		std::printf("  %s+0x%llx %s %s:%lu\n", leaf ? leaf + 1 : name, static_cast<unsigned long long>(frame.AddrPC.Offset - reinterpret_cast<uintptr_t>(module)),
			named ? symbol->Name : "", lined ? line.FileName : "", lined ? line.LineNumber : 0ul);
		std::fflush(stdout);
	}
	std::fflush(stdout);
	return EXCEPTION_EXECUTE_HANDLER;
}

constexpr int kBar = 48, kStep = 12; // the bar's width and its step from picture to picture
constexpr BYTE kDark[3] = { 16, 32, 64 }, kLight[3] = { 240, 224, 192 };

double Now()
{
	LARGE_INTEGER t{}, f{};
	QueryPerformanceCounter(&t);
	QueryPerformanceFrequency(&f);
	return static_cast<double>(t.QuadPart) * 1000.0 / static_cast<double>(f.QuadPart);
}

// What the game knows of its pictures by itself, for MeasureChecks: when each call that shows one came back, and what the picture was
struct Played
{
	double back;
	int x;
};
std::vector<Played> gPlayed;
template <class Result>
Result Came(Result result, int x)
{
	gPlayed.push_back({ Now(), x });
	return result;
}

// Until a time of Now(). Sleep() is up to 16 ms late here, which made the game's pictures come more unevenly than they are meant to
void WaitTill(double when)
{
	static const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
	for (double left = when - Now(); left > 0.0; left = when - Now())
	{
		LARGE_INTEGER due{};
		due.QuadPart = -static_cast<LONGLONG>(left * 1e4) - 1;
		if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
			WaitForSingleObject(timer, 1000u);
		else
			Sleep(1);
	}
}

// Who has the keyboard, for what goes wrong where the window has to have it: something else on the machine can come to the front
std::string InFront(HWND window)
{
	const HWND front = GetForegroundWindow();
	if (front == window)
		return "the window is in front";
	char title[80]{}, name[80]{};
	DWORD process = 0u;
	GetWindowThreadProcessId(front, &process);
	GetClassNameA(front, name, static_cast<int>(std::size(name)));
	GetWindowTextA(front, title, static_cast<int>(std::size(title)));
	return front ? "in front is '" + std::string(title) + "', a " + name + " of process " + std::to_string(process) : "no window is in front";
}

class Game
{
public:
	virtual ~Game() = default;
	virtual bool Start(HWND window, UINT w, UINT h) = 0;
	virtual bool Frame(int x) = 0; // draws and shows one picture with the bar at x
	virtual bool Resize(UINT w, UINT h) = 0;
	virtual bool Stretches() const { return true; } // the picture can have another size than the window
	virtual ID3D12CommandQueue* Queue() const { return nullptr; }
	virtual IDXGISwapChain* Chain() const { return nullptr; }
	UINT width = 0u, height = 0u;
};
UINT gChainFlags = 0u; // of the games' swap chains

DXGI_SWAP_CHAIN_DESC1 ChainDesc(UINT w, UINT h)
{
	DXGI_SWAP_CHAIN_DESC1 d{};
	d.Width = w;
	d.Height = h;
	d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
	d.SampleDesc.Count = 1u;
	d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
	d.BufferCount = 3u;
	d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
	d.Flags = gChainFlags;
	return d;
}

ComPtr<IDXGIAdapter> Warp(IDXGIFactory4* factory)
{
	ComPtr<IDXGIAdapter> a;
	factory->EnumWarpAdapter(IID_PPV_ARGS(&a));
	return a;
}

class Game11 final : public Game
{
public:
	IDXGISwapChain* Chain() const override { return chain.Get(); }
	bool Start(HWND window, UINT w, UINT h) override
	{
		width = w;
		height = h;
		ComPtr<IDXGIFactory4> factory;
		if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
			return false;
		const auto adapter = Warp(factory.Get());
		const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
		ComPtr<ID3D11DeviceContext> c;
		if (FAILED(D3D11CreateDevice(adapter.Get(), adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_WARP, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &device, nullptr, &c)) ||
			FAILED(c.As(&context)))
			return false;
		const auto d = ChainDesc(w, h);
		return SUCCEEDED(factory->CreateSwapChainForHwnd(device.Get(), window, &d, nullptr, nullptr, &chain)) && Target();
	}
	bool Frame(int x) override
	{
		const auto color = [](const BYTE* c, float* out) { for (int i = 0; i < 3; ++i) out[i] = static_cast<float>(c[i]) / 255.0f; out[3] = 1.0f; };
		float dark[4], light[4];
		color(kDark, dark);
		color(kLight, light);
		context->ClearRenderTargetView(target.Get(), dark);
		const D3D11_RECT bar{ x, 0, x + kBar, static_cast<LONG>(height) };
		context->ClearView(target.Get(), light, &bar, 1u);
		return SUCCEEDED(Came(chain->Present(0, 0), x));
	}
	bool Resize(UINT w, UINT h) override
	{
		target.Reset();
		context->ClearState();
		context->Flush();
		width = w;
		height = h;
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0)) && Target();
	}

private:
	bool Target()
	{
		ComPtr<ID3D11Texture2D> back;
		return SUCCEEDED(chain->GetBuffer(0, IID_PPV_ARGS(&back))) && SUCCEEDED(device->CreateRenderTargetView(back.Get(), nullptr, &target));
	}
	ComPtr<ID3D11Device> device;
	ComPtr<ID3D11DeviceContext1> context;
	ComPtr<IDXGISwapChain1> chain;
	ComPtr<ID3D11RenderTargetView> target;
};

// Another mod's window over the game: the mouse goes through it, and it has a larger picture than the game's and more of them. It lies beside the display
// here, or it would be in the way of the looks at the game
class LaidOverIt
{
public:
	~LaidOverIt() { Stop(); }
	void Start()
	{
		thread = std::thread([this] {
			WNDCLASSW wc{};
			wc.lpfnWndProc = DefWindowProcW;
			wc.hInstance = GetModuleHandleW(nullptr);
			wc.lpszClassName = L"StandaloneTestOverlay";
			RegisterClassW(&wc);
			const HWND window = CreateWindowExW(WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE, wc.lpszClassName, L"overlay", WS_POPUP, -4000, -4000, 1280, 800, nullptr,
				nullptr, wc.hInstance, nullptr);
			SetLayeredWindowAttributes(window, 0, 200, LWA_ALPHA);
			ShowWindow(window, SW_SHOWNOACTIVATE);
			ComPtr<IDXGIFactory4> factory;
			ComPtr<ID3D11Device> device;
			ComPtr<ID3D11DeviceContext> context;
			ComPtr<IDXGISwapChain> chain;
			ComPtr<ID3D11Texture2D> back;
			ComPtr<ID3D11RenderTargetView> target;
			DXGI_SWAP_CHAIN_DESC d{};
			d.BufferDesc = { 1280, 800, {}, DXGI_FORMAT_R8G8B8A8_UNORM, {}, {} };
			d.SampleDesc.Count = 1;
			d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
			d.BufferCount = 1; // the older kind: the newer one can't be transparent
			d.OutputWindow = window;
			d.Windowed = TRUE;
			const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
			if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))))
				return;
			const auto adapter = Warp(factory.Get());
			if (FAILED(D3D11CreateDevice(adapter.Get(), adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_WARP, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &device, nullptr, &context)) ||
				FAILED(factory->CreateSwapChain(device.Get(), &d, &chain)) || FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&back))) ||
				FAILED(device->CreateRenderTargetView(back.Get(), nullptr, &target)))
				return;
			while (!over.load())
			{
				MSG m{};
				while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
					DispatchMessageW(&m);
				// Its menu is open for half of the time, and it takes the mouse then
				SetWindowLongPtrW(window, GWL_EXSTYLE, (GetWindowLongPtrW(window, GWL_EXSTYLE) & ~static_cast<LONG_PTR>(WS_EX_TRANSPARENT)) | (shown % 100u < 50u ? WS_EX_TRANSPARENT : 0));
				const float red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
				context->ClearRenderTargetView(target.Get(), red);
				if (FAILED(chain->Present(0, 0)))
					break;
				++shown;
				Sleep(10);
			}
			target.Reset();
			back.Reset();
			chain.Reset();
			DestroyWindow(window);
		});
	}
	void Stop()
	{
		over = true;
		if (thread.joinable())
			thread.join();
	}
	std::atomic<uint32_t> shown{ 0u };

private:
	std::atomic<bool> over{ false };
	std::thread thread;
};

// The debug layer sees what the standalone does with the game's queue and buffers
// Says which call of a game failed, a check only tells that the game didn't go on
bool Went(HRESULT hr, const char* call, ID3D12Device* device)
{
	if (SUCCEEDED(hr))
		return true;
	std::printf("the game's %s: 0x%08lx, its device: 0x%08lx\n", call, static_cast<unsigned long>(hr), static_cast<unsigned long>(device->GetDeviceRemovedReason()));
	return false;
}

struct DebugMessages
{
	ComPtr<ID3D12InfoQueue> messages;
	int Errors(std::string& first)
	{
		if (!messages)
			return -1;
		int errors = 0;
		for (UINT64 i = 0; i < messages->GetNumStoredMessages(); ++i)
		{
			SIZE_T bytes = 0;
			messages->GetMessage(i, nullptr, &bytes);
			std::vector<char> data(bytes);
			auto* m = reinterpret_cast<D3D12_MESSAGE*>(data.data());
			if (FAILED(messages->GetMessage(i, m, &bytes)) || m->Severity > D3D12_MESSAGE_SEVERITY_ERROR)
				continue;
			if (++errors == 1)
				first.assign(m->pDescription, m->DescriptionByteLength ? m->DescriptionByteLength - 1u : 0u);
		}
		return errors;
	}
};

// An overlay that comes into a game which already runs and looks for the game's queue: the direct ones that it sees at work
struct Overlay
{
	using ExecuteFn = void(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
	static void Install(ID3D12CommandQueue* of)
	{
		void** const slot = *reinterpret_cast<void***>(of) + 10; // ExecuteCommandLists
		if (*slot == reinterpret_cast<void*>(&Execute))
			return;
		execute = reinterpret_cast<ExecuteFn>(*slot);
		DWORD before = 0;
		VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &before);
		*slot = reinterpret_cast<void*>(&Execute);
		VirtualProtect(slot, sizeof(void*), before, &before);
	}
	static void STDMETHODCALLTYPE Execute(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists)
	{
		if (looks)
		{
			const D3D12_COMMAND_LIST_TYPE type = queue->GetDesc().Type;
			std::scoped_lock guard(lock);
			(type == D3D12_COMMAND_LIST_TYPE_DIRECT ? direct : others).insert(queue);
		}
		execute(queue, count, lists);
	}
	static inline ExecuteFn execute = nullptr;
	static inline std::atomic_bool looks = false;
	static inline std::mutex lock;
	static inline std::set<ID3D12CommandQueue*> direct, others;
};

class Game12 final : public Game, public DebugMessages
{
public:
	~Game12() override { Wait(done); }
	ID3D12CommandQueue* Queue() const override { return queue.Get(); }
	IDXGISwapChain* Chain() const override { return chain.Get(); }
	bool Start(HWND window, UINT w, UINT h) override
	{
		width = w;
		height = h;
		ComPtr<IDXGIFactory4> factory;
		if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) ||
			FAILED(D3D12CreateDevice(Warp(factory.Get()).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
			return false;
		device.As(&messages);
		D3D12_COMMAND_QUEUE_DESC q{};
		D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 3, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
		if (FAILED(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue))) || FAILED(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap))) ||
			FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
			return false;
		for (auto& a : allocators)
			if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a))))
				return false;
		if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0].Get(), nullptr, IID_PPV_ARGS(&list))))
			return false;
		list->Close();
		Overlay::Install(queue.Get());
		const auto d = ChainDesc(w, h);
		ComPtr<IDXGISwapChain1> c;
		return SUCCEEDED(factory->CreateSwapChainForHwnd(queue.Get(), window, &d, nullptr, nullptr, &c)) && SUCCEEDED(c.As(&chain)) && Targets();
	}
	bool Frame(int x) override
	{
		const UINT i = chain->GetCurrentBackBufferIndex();
		if (!Wait(used[i]) && !Went(HRESULT_FROM_WIN32(WAIT_TIMEOUT), "wait for the graphics card", device.Get()))
			return false;
		allocators[i]->Reset();
		list->Reset(allocators[i].Get(), nullptr);
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { buffers[i].Get(), 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET };
		list->ResourceBarrier(1, &b);
		const auto color = [](const BYTE* c, float* out) { for (int k = 0; k < 3; ++k) out[k] = static_cast<float>(c[k]) / 255.0f; out[3] = 1.0f; };
		float dark[4], light[4];
		color(kDark, dark);
		color(kLight, light);
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		at.ptr += static_cast<SIZE_T>(i) * device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		const D3D12_RECT bar{ x, 0, (std::min)(x + kBar, static_cast<int>(width)), static_cast<LONG>(height) };
		list->ClearRenderTargetView(at, dark, 0, nullptr);
		if (bar.right > bar.left)
			list->ClearRenderTargetView(at, light, 1, &bar);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1, &b);
		list->Close();
		ID3D12CommandList* lists[] = { list.Get() };
		queue->ExecuteCommandLists(1, lists);
		const HRESULT hr = Came(chain->Present(0, 0), x);
		queue->Signal(fence.Get(), ++done); // behind the present, which uses the buffer too
		used[i] = done;
		return Went(hr, "Present", device.Get());
	}
	bool Resize(UINT w, UINT h) override
	{
		if (!Wait(done))
			return false;
		for (auto& b : buffers)
			b.Reset();
		width = w;
		height = h;
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0)) && Targets();
	}
	// Two pictures, and the graphics card stands still for so long with the first: 1 if the game was through with the second before that was over, 0 if
	// not, below 0 on a failure
	int Ahead(int x, DWORD ms)
	{
		if (!Wait(done) || (!gate && FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate)))) || FAILED(queue->Wait(gate.Get(), ++shut)))
			return -1;
		const bool first = Frame(x);
		std::thread opens([&] { Sleep(ms); gate->Signal(shut); });
		const bool second = Frame(x + kStep);
		const int ahead = gate->GetCompletedValue() < shut ? 1 : 0;
		opens.join();
		return first && second ? ahead : -1;
	}

private:
	bool Targets()
	{
		auto at = heap->GetCPUDescriptorHandleForHeapStart();
		for (UINT i = 0; i < 3u; ++i, at.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV))
		{
			if (FAILED(chain->GetBuffer(i, IID_PPV_ARGS(&buffers[i]))))
				return false;
			device->CreateRenderTargetView(buffers[i].Get(), nullptr, at);
		}
		return true;
	}
	bool Wait(UINT64 value)
	{
		if (!fence || fence->GetCompletedValue() >= value)
			return true;
		const HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
		fence->SetEventOnCompletion(value, e);
		const bool ok = WaitForSingleObject(e, 5000) == WAIT_OBJECT_0;
		CloseHandle(e);
		return ok;
	}
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12CommandAllocator> allocators[3];
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence, gate;
	ComPtr<ID3D12Resource> buffers[3];
	ComPtr<IDXGISwapChain3> chain;
	UINT64 done = 0u, used[3]{}, shut = 0u;
};

class Game10 final : public Game
{
public:
	// overlay: as Game9's
	explicit Game10(bool o = false) : overlay(o) {}
	bool Start(HWND window, UINT w, UINT h) override
	{
		width = w;
		height = h;
		DXGI_SWAP_CHAIN_DESC d{};
		d.BufferDesc = { w, h, {}, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED, DXGI_MODE_SCALING_UNSPECIFIED };
		d.SampleDesc.Count = 1u;
		d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
		d.BufferCount = 1u;
		d.OutputWindow = window;
		d.Windowed = TRUE;
		d.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
		return SUCCEEDED(D3D10CreateDeviceAndSwapChain1(nullptr, D3D10_DRIVER_TYPE_WARP, nullptr, D3D10_CREATE_DEVICE_BGRA_SUPPORT, D3D10_FEATURE_LEVEL_10_1,
			D3D10_1_SDK_VERSION, &d, &chain, &device)) && (!overlay || Make());
	}
	bool Frame(int x) override
	{
		ComPtr<ID3D10Texture2D> back;
		if (FAILED(chain->GetBuffer(0, IID_PPV_ARGS(&back))))
			return false;
		pixels.resize(static_cast<size_t>(width) * height);
		const auto color = [](const BYTE* c) { return 0xFF000000u | static_cast<DWORD>(c[2]) << 16 | static_cast<DWORD>(c[1]) << 8 | c[0]; };
		for (UINT i = 0; i < static_cast<UINT>(pixels.size()); ++i)
			pixels[i] = color(static_cast<int>(i % width) >= x && static_cast<int>(i % width) < x + kBar ? kLight : kDark);
		device->UpdateSubresource(back.Get(), 0, nullptr, pixels.data(), width * 4u, 0);
		if (overlay && !Over(back.Get()))
			return false;
		return SUCCEEDED(Came(chain->Present(0, 0), x));
	}
	bool Resize(UINT w, UINT h) override
	{
		width = w;
		height = h;
		return SUCCEEDED(chain->ResizeBuffers(0, w, h, DXGI_FORMAT_UNKNOWN, 0));
	}

private:
	bool Make();
	bool Over(ID3D10Texture2D* back);
	const bool overlay;
	ComPtr<ID3D10VertexShader> corners;
	ComPtr<ID3D10PixelShader> plain;
	ComPtr<ID3D10BlendState> blended;
	ComPtr<ID3D10DepthStencilState> flat;
	ComPtr<ID3D10RasterizerState> both;
	ComPtr<ID3D10Buffer> box;
	ComPtr<ID3D10Device1> device;
	ComPtr<IDXGISwapChain> chain;
	std::vector<DWORD> pixels;
};

class Game9 final : public Game
{
public:
	// overlay: a tint over everything and an interface over a part, both blended over the finished picture
	Game9(bool e, bool o) : ex(e), overlay(o) {}
	static constexpr int kInterface[4] = { 20, 30, 140, 90 };
	~Game9() override
	{
		if (!device)
			return;
		const ULONG left = device.Detach()->Release(); // the standalone's textures must not keep it
		Check("the device goes when the game lets it go", left == 0u, std::to_string(left) + " references left");
	}
	bool Start(HWND w, UINT width9, UINT height9) override
	{
		width = width9;
		height = height9;
		window = w;
		D3D9ON12_ARGS any{};
		any.Enable9On12 = TRUE;
		D3DPRESENT_PARAMETERS p = Parameters();
		HRESULT hr = E_FAIL;
		for (const bool on12 : { false, true })
		{
			parent.Reset();
			if (ex)
			{
				ComPtr<IDirect3D9Ex> e;
				hr = on12 ? Direct3DCreate9On12Ex(D3D_SDK_VERSION, &any, 1u, &e) : Direct3DCreate9Ex(D3D_SDK_VERSION, &e);
				ComPtr<IDirect3DDevice9Ex> d;
				if (SUCCEEDED(hr))
					hr = e->CreateDeviceEx(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, window, D3DCREATE_SOFTWARE_VERTEXPROCESSING, &p, nullptr, &d);
				parent = e;
				device = d;
			}
			else
			{
				parent.Attach(on12 ? Direct3DCreate9On12(D3D_SDK_VERSION, &any, 1u) : Direct3DCreate9(D3D_SDK_VERSION));
				hr = parent ? parent->CreateDevice(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, window, D3DCREATE_SOFTWARE_VERTEXPROCESSING, &p, &device) : E_FAIL;
			}
			std::printf("Direct3D 9%s%s: 0x%08lx\n", ex ? "Ex" : "", on12 ? " on Direct3D 12" : "", static_cast<unsigned long>(hr));
			if (SUCCEEDED(hr) && device)
				return true;
		}
		missing = true;
		return false;
	}
	bool Frame(int x) override
	{
		const auto color = [](const BYTE* c) { return D3DCOLOR_XRGB(c[0], c[1], c[2]); };
		const D3DRECT bar{ x, 0, (std::min)(x + kBar, static_cast<int>(width)), static_cast<LONG>(height) };
		device->Clear(0, nullptr, D3DCLEAR_TARGET, color(kDark), 1.0f, 0);
		device->Clear(1, &bar, D3DCLEAR_TARGET, color(kLight), 1.0f, 0);
		if (overlay && SUCCEEDED(device->BeginScene()))
		{
			struct Corner { float x, y, z, w; D3DCOLOR color; };
			const auto over = [&](float left, float top, float right, float bottom, D3DCOLOR c, bool blended) {
				const Corner corners[4] = { { left, top, 0.5f, 1.0f, c }, { right, top, 0.5f, 1.0f, c }, { left, bottom, 0.5f, 1.0f, c }, { right, bottom, 0.5f, 1.0f, c } };
				device->SetRenderState(D3DRS_ALPHABLENDENABLE, blended);
				device->DrawPrimitiveUP(D3DPT_TRIANGLESTRIP, 2u, corners, sizeof(Corner));
			};
			device->SetRenderState(D3DRS_ZENABLE, D3DZB_FALSE);
			device->SetRenderState(D3DRS_LIGHTING, FALSE);
			device->SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE);
			device->SetRenderState(D3DRS_SRCBLEND, D3DBLEND_SRCALPHA);
			device->SetRenderState(D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA);
			device->SetFVF(D3DFVF_XYZRHW | D3DFVF_DIFFUSE);
			over(0.0f, 0.0f, 10.0f, 10.0f, 0xFF102030u, false); // the last thing of the scene
			over(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0x40FF0000u, true);
			over(kInterface[0], kInterface[1], kInterface[2], kInterface[3], 0xC000FF00u, true);
			device->EndScene();
		}
		return SUCCEEDED(Came(device->Present(nullptr, nullptr, nullptr, nullptr), x));
	}
	bool Resize(UINT w, UINT h) override
	{
		width = w;
		height = h;
		D3DPRESENT_PARAMETERS p = Parameters();
		const HRESULT hr = device->Reset(&p);
		if (FAILED(hr))
			std::printf("Direct3D 9: Reset 0x%08lx\n", static_cast<unsigned long>(hr));
		return SUCCEEDED(hr);
	}
	bool missing = false; // no device of this kind here

private:
	D3DPRESENT_PARAMETERS Parameters() const
	{
		D3DPRESENT_PARAMETERS p{};
		p.BackBufferWidth = width;
		p.BackBufferHeight = height;
		p.BackBufferFormat = D3DFMT_X8R8G8B8;
		p.BackBufferCount = 1u;
		p.SwapEffect = D3DSWAPEFFECT_DISCARD;
		p.hDeviceWindow = window;
		p.Windowed = TRUE;
		p.PresentationInterval = D3DPRESENT_INTERVAL_IMMEDIATE;
		return p;
	}
	bool ex, overlay;
	HWND window = nullptr;
	ComPtr<IDirect3D9> parent;
	ComPtr<IDirect3DDevice9> device;
};

// Windows has Direct3D 8 for 32-bit programs only. whole: the game asks for the full screen in 16 bits a pixel, as most of its time did, and gets a window
class Game8 final : public Game
{
public:
	Game8(bool o, bool f) : overlay(o), whole(f) {}
	~Game8() override
	{
		if (!device)
			return;
		const ULONG left = device.Detach()->Release(); // the standalone's surfaces must not keep it
		Check("the device goes when the game lets it go", left == 0u, std::to_string(left) + " references left");
	}
	bool Start(HWND w, UINT width8, UINT height8) override
	{
		width = width8;
		height = height8;
		window = w;
		const HMODULE dll = LoadLibraryW(L"d3d8.dll");
		const auto create = dll ? reinterpret_cast<direct3d8::CreateFn>(GetProcAddress(dll, "Direct3DCreate8")) : nullptr;
		parent.Attach(create ? create(direct3d8::kSdkVersion) : nullptr);
		direct3d8::PresentParameters p = Parameters();
		const HRESULT hr = parent ? parent->CreateDevice(0u, direct3d8::kHardware, window, direct3d8::kSoftwareVertices, &p, &device) : E_NOINTERFACE;
		std::printf("Direct3D 8: 0x%08lx\n", static_cast<unsigned long>(hr));
		missing = FAILED(hr) || !device;
		return !missing;
	}
	bool Frame(int x) override
	{
		const auto color = [](const BYTE* c) { return 0xFF000000u | static_cast<DWORD>(c[0]) << 16u | static_cast<DWORD>(c[1]) << 8u | c[2]; };
		const direct3d8::Rect bar{ x, 0, (std::min)(x + kBar, static_cast<int>(width)), static_cast<LONG>(height) };
		device->Clear(0u, nullptr, 1u, color(kDark), 1.0f, 0u);
		device->Clear(1u, &bar, 1u, color(kLight), 1.0f, 0u);
		if (overlay && SUCCEEDED(device->BeginScene()))
		{
			struct Corner { float x, y, z, w; DWORD color; };
			const auto over = [&](float left, float top, float right, float bottom, DWORD c, bool blended) {
				const Corner corners[4] = { { left, top, 0.5f, 1.0f, c }, { right, top, 0.5f, 1.0f, c }, { left, bottom, 0.5f, 1.0f, c }, { right, bottom, 0.5f, 1.0f, c } };
				device->SetRenderState(direct3d8::kAlphaBlend, blended);
				device->DrawPrimitiveUP(5u, 2u, corners, sizeof(Corner)); // D3DPT_TRIANGLESTRIP
			};
			device->SetRenderState(direct3d8::kZEnable, 0u);
			device->SetRenderState(direct3d8::kLighting, 0u);
			device->SetRenderState(direct3d8::kCullMode, 1u);
			device->SetRenderState(direct3d8::kSrcBlend, 5u);
			device->SetRenderState(direct3d8::kDestBlend, 6u);
			device->SetVertexShader(0x44u); // D3DFVF_XYZRHW | D3DFVF_DIFFUSE
			const auto& box = Game9::kInterface;
			over(0.0f, 0.0f, 10.0f, 10.0f, 0xFF102030u, false); // the last thing of the scene
			over(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0x40FF0000u, true);
			over(static_cast<float>(box[0]), static_cast<float>(box[1]), static_cast<float>(box[2]), static_cast<float>(box[3]), 0xC000FF00u, true);
			device->EndScene();
		}
		return SUCCEEDED(Came(device->Present(nullptr, nullptr, nullptr, nullptr), x));
	}
	bool Resize(UINT w, UINT h) override
	{
		width = w;
		height = h;
		direct3d8::PresentParameters p = Parameters();
		const HRESULT hr = device->Reset(&p);
		if (FAILED(hr))
			std::printf("Direct3D 8: Reset 0x%08lx\n", static_cast<unsigned long>(hr));
		return SUCCEEDED(hr);
	}
	bool missing = false; // no device of this kind here

private:
	direct3d8::PresentParameters Parameters() const
	{
		direct3d8::PresentParameters p{};
		p.width = width;
		p.height = height;
		p.format = whole ? direct3d8::kR5G6B5 : direct3d8::kX8R8G8B8;
		p.count = 1u;
		p.swapEffect = direct3d8::kSwapDiscard;
		p.window = window;
		p.windowed = whole ? FALSE : TRUE;
		return p;
	}
	bool overlay, whole;
	HWND window = nullptr;
	ComPtr<direct3d8::Direct3D> parent;
	ComPtr<direct3d8::Device> device;
};

bool Game10::Make()
{
	using Compile = HRESULT(WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);
	const auto compile = reinterpret_cast<Compile>(GetProcAddress(LoadLibraryW(L"d3dcompiler_47.dll"), "D3DCompile"));
	static constexpr char kCode[] = "cbuffer Box : register(b0) { float4 box, color; };"
		"float4 Corners(uint i : SV_VertexID) : SV_Position { return float4(i & 1 ? box.z : box.x, i >> 1 ? box.w : box.y, 0.5, 1); }"
		"float4 Plain() : SV_Target { return color; }";
	ComPtr<ID3DBlob> vs, ps;
	if (!compile || FAILED(compile(kCode, sizeof(kCode) - 1u, nullptr, nullptr, nullptr, "Corners", "vs_4_0", 0u, 0u, &vs, nullptr)) ||
		FAILED(compile(kCode, sizeof(kCode) - 1u, nullptr, nullptr, nullptr, "Plain", "ps_4_0", 0u, 0u, &ps, nullptr)))
		return false;
	D3D10_BLEND_DESC b{};
	b.BlendEnable[0] = TRUE;
	b.SrcBlend = b.SrcBlendAlpha = D3D10_BLEND_SRC_ALPHA;
	b.DestBlend = b.DestBlendAlpha = D3D10_BLEND_INV_SRC_ALPHA;
	b.BlendOp = b.BlendOpAlpha = D3D10_BLEND_OP_ADD;
	b.RenderTargetWriteMask[0] = D3D10_COLOR_WRITE_ENABLE_ALL;
	D3D10_DEPTH_STENCIL_DESC z{};
	z.DepthFunc = D3D10_COMPARISON_ALWAYS;
	z.FrontFace = z.BackFace = { D3D10_STENCIL_OP_KEEP, D3D10_STENCIL_OP_KEEP, D3D10_STENCIL_OP_KEEP, D3D10_COMPARISON_ALWAYS };
	D3D10_RASTERIZER_DESC r{};
	r.FillMode = D3D10_FILL_SOLID;
	r.CullMode = D3D10_CULL_NONE;
	r.DepthClipEnable = TRUE;
	D3D10_BUFFER_DESC c{};
	c.ByteWidth = 32u;
	c.BindFlags = D3D10_BIND_CONSTANT_BUFFER;
	return SUCCEEDED(device->CreateVertexShader(vs->GetBufferPointer(), vs->GetBufferSize(), &corners)) &&
		SUCCEEDED(device->CreatePixelShader(ps->GetBufferPointer(), ps->GetBufferSize(), &plain)) && SUCCEEDED(device->CreateBlendState(&b, &blended)) &&
		SUCCEEDED(device->CreateDepthStencilState(&z, &flat)) && SUCCEEDED(device->CreateRasterizerState(&r, &both)) && SUCCEEDED(device->CreateBuffer(&c, nullptr, &box));
}
// The last thing of the scene, a tint over everything and an interface over a part
bool Game10::Over(ID3D10Texture2D* back)
{
	ComPtr<ID3D10RenderTargetView> target;
	if (FAILED(device->CreateRenderTargetView(back, nullptr, &target)))
		return false;
	const D3D10_VIEWPORT viewport{ 0, 0, width, height, 0.0f, 1.0f };
	device->OMSetRenderTargets(1u, target.GetAddressOf(), nullptr);
	device->RSSetViewports(1u, &viewport);
	device->RSSetState(both.Get());
	device->OMSetDepthStencilState(flat.Get(), 0u);
	device->IASetPrimitiveTopology(D3D10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
	device->IASetInputLayout(nullptr);
	device->VSSetShader(corners.Get());
	device->PSSetShader(plain.Get());
	device->VSSetConstantBuffers(0u, 1u, box.GetAddressOf());
	device->PSSetConstantBuffers(0u, 1u, box.GetAddressOf());
	const auto over = [&](float left, float top, float right, float bottom, std::array<float, 4> color, bool mixed, bool instanced) {
		const auto x = [&](float v) { return 2.0f * v / static_cast<float>(width) - 1.0f; };
		const auto y = [&](float v) { return 1.0f - 2.0f * v / static_cast<float>(height); };
		const float all[8] = { x(left), y(top), x(right), y(bottom), color[0], color[1], color[2], color[3] };
		device->UpdateSubresource(box.Get(), 0u, nullptr, all, 0u, 0u);
		static constexpr FLOAT kOnes[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
		device->OMSetBlendState(mixed ? blended.Get() : nullptr, kOnes, 0xFFFFFFFFu);
		if (instanced)
			device->DrawInstanced(4u, 1u, 0u, 0u);
		else
			device->Draw(4u, 0u);
	};
	over(0.0f, 0.0f, 10.0f, 10.0f, { 0.1f, 0.2f, 0.3f, 1.0f }, false, false);
	over(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), { 1.0f, 0.0f, 0.0f, 0.25f }, true, false);
	over(static_cast<float>(Game9::kInterface[0]), static_cast<float>(Game9::kInterface[1]), static_cast<float>(Game9::kInterface[2]), static_cast<float>(Game9::kInterface[3]),
		{ 0.0f, 1.0f, 0.0f, 0.75f }, true, true);
	// The game's state is the game's: what was set is still there
	ComPtr<ID3D10VertexShader> shader;
	device->VSGetShader(&shader);
	return shader == corners;
}

class GameGl final : public Game
{
public:
	// overlay: as Game9's
	explicit GameGl(bool o = false) : overlay(o) {}
	~GameGl() override
	{
		wglMakeCurrent(nullptr, nullptr);
		if (context)
			wglDeleteContext(context);
	}
	bool Start(HWND window, UINT w, UINT h) override
	{
		width = w;
		height = h;
		dc = GetDC(window);
		PIXELFORMATDESCRIPTOR d{};
		d.nSize = sizeof(d);
		d.nVersion = 1;
		d.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
		d.iPixelType = PFD_TYPE_RGBA;
		d.cColorBits = 32;
		const int format = ChoosePixelFormat(dc, &d);
		if (!format || !SetPixelFormat(dc, format, &d) || !(context = wglCreateContext(dc)) || !wglMakeCurrent(dc, context))
			return false;
		std::printf("OpenGL %s, %s\n", glGetString(GL_VERSION), glGetString(GL_RENDERER));
		if (!overlay)
			return true;
		const auto driver = [](auto& function, const char* name) { return (function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(wglGetProcAddress(name))) != nullptr; };
		missing = !driver(bindFramebuffer, "glBindFramebuffer") || !driver(genFramebuffers, "glGenFramebuffers") || !driver(framebufferTexture, "glFramebufferTexture2D") ||
			!driver(drawRange, "glDrawRangeElements");
		if (missing)
			return false;
		glGenTextures(1, &texture);
		glBindTexture(GL_TEXTURE_2D, texture);
		glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
		glBindTexture(GL_TEXTURE_2D, 0);
		genFramebuffers(1, &aside);
		bindFramebuffer(kBoth, aside);
		framebufferTexture(kBoth, 0x8CE0, GL_TEXTURE_2D, texture, 0);
		bindFramebuffer(kBoth, 0);
		return glGetError() == GL_NO_ERROR;
	}
	bool Frame(int x) override
	{
		const auto clear = [](const BYTE* c) {
			glClearColor(static_cast<float>(c[0]) / 255.0f, static_cast<float>(c[1]) / 255.0f, static_cast<float>(c[2]) / 255.0f, 1.0f);
			glClear(GL_COLOR_BUFFER_BIT);
		};
		glDisable(GL_SCISSOR_TEST);
		clear(kDark);
		glEnable(GL_SCISSOR_TEST);
		glScissor(x, 0, kBar, static_cast<GLsizei>(height));
		clear(kLight);
		if (overlay)
			Over();
		GLint bound = 0;
		if (overlay)
			glGetIntegerv(0x8CA6, &bound); // GL_DRAW_FRAMEBUFFER_BINDING
		return Came(SwapBuffers(dc), x) != FALSE && glIsEnabled(GL_SCISSOR_TEST) && glGetError() == GL_NO_ERROR && bound == 0; // the game's state is the game's
	}
	bool Resize(UINT w, UINT h) override
	{
		width = w;
		height = h;
		glViewport(0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h));
		return true;
	}
	bool Stretches() const override { return false; }
	bool missing = false; // the driver is too old for the interface to be found

private:
	static constexpr GLenum kBoth = 0x8D40; // GL_FRAMEBUFFER
	// The last thing of the scene, a tint over everything and an interface over a part, each drawn by other functions. In between something is blended into a texture,
	// which isn't the picture
	void Over()
	{
		struct Corner { float x, y; GLubyte color[4]; };
		const auto corners = [&](float left, float top, float right, float bottom, GLubyte red, GLubyte green, GLubyte blue, GLubyte alpha) {
			const auto at = [&](float x, float y) { return Corner{ 2.0f * x / width - 1.0f, 1.0f - 2.0f * y / height, { red, green, blue, alpha } }; };
			return std::array<Corner, 4>{ at(left, top), at(right, top), at(right, bottom), at(left, bottom) };
		};
		const auto begun = [](const std::array<Corner, 4>& all) {
			glBegin(GL_QUADS);
			for (const Corner& c : all)
			{
				glColor4ubv(c.color);
				glVertex2f(c.x, c.y);
			}
			glEnd();
		};
		glDisable(GL_SCISSOR_TEST);
		glDisable(GL_DEPTH_TEST);
		glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
		glDisable(GL_BLEND);
		begun(corners(0.0f, 0.0f, 10.0f, 10.0f, 0x10, 0x20, 0x30, 0xFF));
		glEnable(GL_BLEND);
		begun(corners(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0xFF, 0x00, 0x00, 0x40));
		bindFramebuffer(kBoth, aside);
		begun(corners(0.0f, 0.0f, 50.0f, 50.0f, 0xFF, 0xFF, 0xFF, 0x80));
		bindFramebuffer(kBoth, 0);
		const auto panel = corners(static_cast<float>(Game9::kInterface[0]), static_cast<float>(Game9::kInterface[1]), static_cast<float>(Game9::kInterface[2]),
			static_cast<float>(Game9::kInterface[3]), 0x00, 0xFF, 0x00, 0xC0);
		static constexpr GLushort kOrder[] = { 0, 1, 2, 3 };
		glEnableClientState(GL_VERTEX_ARRAY);
		glEnableClientState(GL_COLOR_ARRAY);
		glVertexPointer(2, GL_FLOAT, sizeof(Corner), &panel[0].x);
		glColorPointer(4, GL_UNSIGNED_BYTE, sizeof(Corner), panel[0].color);
		drawRange(GL_QUADS, 0, 3, 4, GL_UNSIGNED_SHORT, kOrder);
		glDisableClientState(GL_COLOR_ARRAY);
		glDisableClientState(GL_VERTEX_ARRAY);
		glEnable(GL_SCISSOR_TEST);
	}
	const bool overlay;
	HDC dc = nullptr;
	HGLRC context = nullptr;
	GLuint texture = 0u, aside = 0u;
	void(APIENTRY* bindFramebuffer)(GLenum, GLuint) = nullptr;
	void(APIENTRY* genFramebuffers)(GLsizei, GLuint*) = nullptr;
	void(APIENTRY* framebufferTexture)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
	void(APIENTRY* drawRange)(GLenum, GLuint, GLuint, GLsizei, GLenum, const void*) = nullptr;
};

#include "scene_games.h"
#include "layer_checks.h"
#ifdef VULKAN_GAME
#include "vulkan_game.h"
#endif


#include "look_game.h"

std::wstring Folder()
{
	wchar_t path[MAX_PATH]{};
	GetModuleFileNameW(nullptr, path, MAX_PATH);
	std::wstring f(path);
	f.resize(f.find_last_of(L'\\') + 1u);
	return f;
}
const char kLogBefore[] = "the time before\n";
std::string Text(const std::wstring& file)
{
	std::ifstream in(file.c_str(), std::ios::binary);
	std::stringstream s;
	s << in.rdbuf();
	return s.str();
}
size_t Count(const std::string& text, const char* what)
{
	size_t n = 0u;
	for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1u))
		++n;
	return n;
}

constexpr WORD kLatencyKey = VK_F9, kTestKey = VK_F8;
constexpr wchar_t kMeasured[] = L"XeMFG-Measurements-*.csv";

struct Shown
{
	int picture, frame, frames;
	double game, ready, due, shown;
	double right, down; // that Frame Warp turned it by
	double viewRight, viewDown; // that the game's view turned by to this picture, as Frame Warp saw it
	double share;               // of the way from the picture before
};
std::vector<Shown> Record(const std::wstring& file)
{
	std::vector<Shown> all;
	std::istringstream in(Text(file));
	std::string line;
	std::getline(in, line);
	while (std::getline(in, line))
	{
		Shown s{};
		if (sscanf_s(line.c_str(), "%d,%d,%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &s.picture, &s.frame, &s.frames, &s.game, &s.ready, &s.due, &s.shown, &s.right, &s.down,
				&s.viewRight, &s.viewDown, &s.share) == 12)
			all.push_back(s);
	}
	return all;
}

// A row of what the display has where the window is
bool Row(HWND window, int y, std::vector<DWORD>& row)
{
	RECT client{};
	POINT at{};
	GetClientRect(window, &client);
	ClientToScreen(window, &at);
	const HDC screen = GetDC(nullptr), memory = CreateCompatibleDC(screen);
	BITMAPINFO info{};
	info.bmiHeader = { sizeof(BITMAPINFOHEADER), client.right, -1, 1, 32, BI_RGB };
	void* bits = nullptr;
	const HBITMAP bitmap = CreateDIBSection(memory, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
	const HGDIOBJ before = SelectObject(memory, bitmap);
	const bool ok = BitBlt(memory, 0, 0, client.right, 1, screen, at.x, at.y + y, SRCCOPY) != FALSE;
	GdiFlush();
	if (ok)
		row.assign(static_cast<DWORD*>(bits), static_cast<DWORD*>(bits) + client.right);
	SelectObject(memory, before);
	DeleteObject(bitmap);
	DeleteDC(memory);
	ReleaseDC(nullptr, screen);
	return ok;
}
bool Near(DWORD pixel, const BYTE* rgb, int within)
{
	return std::abs(static_cast<int>((pixel >> 16) & 255u) - rgb[0]) <= within && std::abs(static_cast<int>((pixel >> 8) & 255u) - rgb[1]) <= within &&
		std::abs(static_cast<int>(pixel & 255u) - rgb[2]) <= within;
}

struct Seen
{
	int looks = 0, pictures = 0, between = 0, black = 0, other = 0;
};
void Look(HWND window, int height, Seen& seen)
{
	std::vector<DWORD> row;
	if (!Row(window, height * 3 / 4, row) || row.empty())
		return;
	++seen.looks;
	const BYTE half[3] = { static_cast<BYTE>((kDark[0] + kLight[0]) / 2), static_cast<BYTE>((kDark[1] + kLight[1]) / 2), static_cast<BYTE>((kDark[2] + kLight[2]) / 2) };
	int dark = 0, light = 0, mixed = 0, none = 0;
	for (const DWORD p : row)
	{
		dark += Near(p, kDark, 6);
		light += Near(p, kLight, 6);
		mixed += Near(p, half, 8);
		none += (p & 0xFFFFFFu) == 0u;
	}
	const int all = static_cast<int>(row.size());
	if (none > all / 2)
		++seen.black;
	else if (mixed >= kStep && dark > all / 2)
		++seen.between; // the blend of two pictures: only the host has such a frame
	else if (light >= kBar - 4 && dark > all / 2)
		++seen.pictures;
	else
		++seen.other;
}

// Of the file that XEMFG_STANDALONE_MOTION names, where it has both pictures: x, y and the colors of both
std::vector<std::array<int, 8>> Colors(const std::wstring& path)
{
	std::vector<std::array<int, 8>> places;
	std::istringstream lines(Text(path));
	for (std::string line; std::getline(lines, line);)
	{
		std::array<int, 8> p{};
		float m[2], depth;
		if (sscanf_s(line.c_str(), "%d,%d,%f,%f,%f,%d,%d,%d,%d,%d,%d", &p[0], &p[1], &m[0], &m[1], &depth, &p[2], &p[3], &p[4], &p[5], &p[6], &p[7]) == 11)
			places.push_back(p);
	}
	return places.size() == 144u ? places : std::vector<std::array<int, 8>>{};
}

// What the generator gets, against what the game drew (scene_games.h). searched: it has only the camera's motion from the game
template <class Find, class Play>
void SceneChecks(const std::wstring& motion, const Find& find, const Play& play, bool searched = false)
{
	const bool found = find();
	Check(searched ? "what moves by itself is searched for" : "the game's depth and motion vectors are found", found);
	if (!found || !play(24))
		return;
	int wall = 0, wallRight = 0, bar = 0, barRight = 0, panel = 0, panelRight = 0;
	std::string wrong;
	// The places that are looked at are 50 pixels apart and the bar is 48 wide. Where it is between two of them, it is on one in the next picture that
	// is written, eight pictures later
	for (int again = 0; again < 3 && bar == 0; ++again)
	{
		if (again != 0 && !play(8))
			return;
		wall = wallRight = panel = panelRight = 0;
		wrong.clear();
		std::istringstream in(Text(motion));
		std::string line;
		while (std::getline(in, line))
		{
			float x = 0.0f, y = 0.0f, mx = 0.0f, my = 0.0f, depth = 0.0f;
			if (sscanf_s(line.c_str(), "%f,%f,%f,%f,%f", &x, &y, &mx, &my, &depth) != 5)
				continue;
			const auto within = [&](float by) { return x > kPanel[0] - by && x < kPanel[2] + by && y > kPanel[1] - by && y < kPanel[3] + by; };
			bool right = true;
			if (within(-8.0f))
			{
				++panel;
				right = std::fabs(mx) < 0.1f && std::fabs(my) < 0.1f && depth > 0.99f;
				panelRight += right;
			}
			else if (within(8.0f) || y > 290.0f) // the edge of the panel, and where the wall has no pattern
				continue;
			else if (std::fabs(depth - (1.0f - kBarDepth)) < 0.02f)
			{
				++bar;
				right = std::fabs(my) < 0.3f && std::fabs(mx + static_cast<float>(kStep)) < 0.5f; // but for the picture where it starts again on the left
				barRight += right;
			}
			else
			{
				++wall;
				right = std::fabs(mx + static_cast<float>(kPan)) < 0.3f && std::fabs(my) < 0.3f && std::fabs(depth - (1.0f - kWallDepth)) < 0.02f;
				wallRight += right;
			}
			if (!right && wrong.size() < 200u)
				wrong += " " + line;
		}
	}
	const auto share = [](int right, int all) { return std::to_string(right) + " of " + std::to_string(all); };
	Check("the wall has its motion and its depth", wall >= 30 && wallRight * 20 >= wall * 19, share(wallRight, wall) + wrong);
	Check("the panel stands still in front", panel >= 2 && panelRight == panel, share(panelRight, panel));
	if (searched)
		Check("the bar has its own motion", bar >= 1 && barRight * 2 >= bar, share(barRight, bar) + wrong);
	else
		std::printf("the bar: %s\n", share(barRight, bar).c_str());
}

// The interface in a texture of its own: the generator has the scene without it, and the same picture everywhere else
template <class Until, class Play>
void ApartChecks(bool& apart, const std::wstring& motion, const std::wstring& hostLog, const Until& until, const Play& play, bool* lists = nullptr)
{
	apart = true;
	const bool crosses = until(90000.0, [&] { return Count(Text(hostLog), "the picture without the interface, 720x405 in format 28: for the generator") == 1u; });
	Check("the scene without an interface that has its own texture is found", crosses);
	if (!crosses || !play(12))
	{
		apart = false;
		return;
	}
	int covered = 0, differ = 0, beside = 0, same = 0;
	const auto look = [&] {
		covered = differ = beside = same = 0;
		std::istringstream in(Text(motion));
		std::string line;
		while (std::getline(in, line))
		{
			float x = 0.0f, y = 0.0f, other[3]{};
			int c[6]{};
			if (sscanf_s(line.c_str(), "%f,%f,%f,%f,%f,%d,%d,%d,%d,%d,%d", &x, &y, &other[0], &other[1], &other[2], &c[0], &c[1], &c[2], &c[3], &c[4], &c[5]) != 11)
				continue;
			const auto within = [&](float by) { return x > kPanel[0] - by && x < kPanel[2] + by && y > kPanel[1] - by && y < kPanel[3] + by; };
			const int most = (std::max)({ std::abs(c[0] - c[3]), std::abs(c[1] - c[4]), std::abs(c[2] - c[5]) });
			if (within(-8.0f))
				++covered, differ += most > 8;
			else if (!within(8.0f))
				++beside, same += most <= 1;
		}
	};
	look();
	// Behind the interface are four places. The scene's color is nearly the interface's at one in nine, by chance, which made this fail with every
	// seventeenth picture. So where the two differ at some and not at enough, another picture is looked at. With the interface in it they would differ at none
	for (int again = 0; again < 2 && differ > 0 && differ * 4 < covered * 3 && play(8); ++again)
		look();
	Check("behind the interface is the scene", covered >= 3 && differ * 4 >= covered * 3, std::to_string(differ) + " of " + std::to_string(covered) + " places");
	Check("the rest is the picture that is shown", beside >= 60 && same == beside, std::to_string(same) + " of " + std::to_string(beside));
	apart = false;
	if (!lists)
		return;
	// The interface on another command list than the scene, which another thread records. Before that it's over the scene without alpha, where it isn't found
	Check("an interface is known by the order of the draws, over several command lists too", LayersAreKnown());
	const bool plain = play(12);
	look();
	Check("one that is drawn as if it were scene isn't taken for an interface", plain && differ == 0, std::to_string(differ) + " of " + std::to_string(covered) + " places");
	*lists = true;
	const bool found = until(120000.0, [&] { look(); return covered >= 3 && differ * 4 >= covered * 3; });
	Check("the scene without an interface that has its own command list is found", found, std::to_string(differ) + " of " + std::to_string(covered) + " places");
	Check("and the rest is the picture that is shown", beside >= 60 && same == beside, std::to_string(same) + " of " + std::to_string(beside));
	*lists = false;
}

#ifdef _M_X64
#include "bridge_games.h"
#include "built_game.h"
#endif

// Super resolution in the place of a game's own anti-aliasing, which is known by its shader. The game's pass writes two pictures and the scene feed
// can't tell by itself which is shown, nor which way round the offset is
template <class Until, class Play>
void TaaChecks(SceneGame11& game, const std::wstring& log, const std::wstring& told, const Until& until, const Play& play)
{
	const bool known = until(120000.0, [&] { return Count(Text(log), "known by its shader") >= 1u; });
	Check("the game's anti-aliasing is known by its shader", known);
	char want[120];
	std::snprintf(want, sizeof(want), "repeats every 8 frames, stored in uv (x -%u.0, y %u.0 pixels per unit)", game.width, game.height);
	const bool found = known && until(180000.0, [&] { return Count(Text(log), "game camera offset of a known game") >= 1u; });
	Check("its camera's offset is found where it is known to be", found && Count(Text(log), want) >= 1u, want);
	const bool took = found && until(120000.0, [&] { return game.replaced.size() >= 8u; });
	const size_t replaced = game.replaced.size(), pictures = game.pictures;
	const bool goesOn = took && play(24);
	const size_t since = game.replaced.size() - replaced;
	Check("super resolution takes the pass's place", goesOn && since >= 23u, std::to_string(since) + " of " + std::to_string(game.pictures - pictures) + " pictures");
	if (!goesOn || since < 23u)
	{
		std::istringstream lines(Text(log));
		int printed = 0;
		for (std::string line; std::getline(lines, line) && printed < 60;)
			for (const char* about : { "temporal_aa", "camera offset", " dlss ", "TAA", " trace ", "scene:", "super resolution", "audit PROVEN" })
				if (line.find(about) != std::string::npos && line.find(" status ") == std::string::npos)
				{
					std::printf("%s\n", line.substr(0u, 420u).c_str());
					++printed;
					break;
				}
		return;
	}
	// What the upscaler was told is how the picture was moved: to the right and down
	std::vector<std::pair<float, float>> said;
	std::istringstream in(Text(told));
	for (std::string line; std::getline(in, line);)
		if (float x = 0.0f, y = 0.0f; sscanf_s(line.c_str(), "%f,%f", &x, &y) == 2)
			said.emplace_back(x, y);
	int right = 0;
	std::string wrong;
	for (size_t i = 1; i <= 16u && i <= said.size(); ++i)
	{
		const auto &s = said[said.size() - i], &is = game.replaced[game.replaced.size() - i];
		const bool same = std::fabs(s.first - is.first) < 0.01f && std::fabs(s.second - is.second) < 0.01f;
		right += same;
		if (!same && wrong.size() < 200u)
			wrong += " " + std::to_string(s.first) + "," + std::to_string(s.second) + " for " + std::to_string(is.first) + "," + std::to_string(is.second);
	}
	Check("it is told how the picture was moved", right == 16, std::to_string(right) + " of 16" + wrong);
}

// Frame Warp, against what the hand on the mouse did (look_game.h)
template <class Until, class Play>
void LookChecks(HWND window, LookGame11& game, const std::wstring& hostLog, const std::wstring& record, const Until& until, const Play& play)
{
	const std::string mark = "a picture has the mouse of ";
	const bool found = until(90000.0, [&] { return Count(Text(hostLog), mark.c_str()) >= 1u; });
	const std::string said = Text(hostLog);
	const auto yawAt = [&](double ms) { // of the last picture that the game had shown
		double yaw = 0.0;
		for (const auto& p : game.shown)
			if (p.at <= ms + 0.5)
				yaw = p.yaw;
		return yaw;
	};
	// Before anything can be told about the mouse: the turn from one picture to the next, out of the motion between them
	double turned = 0.0, wrong = 0.0, before = 0.0;
	int turns = 0;
	for (const Shown& s : Record(record))
	{
		if (s.frame != s.frames)
			continue;
		if (before != 0.0 && s.frames > 1)
		{
			const double turn = yawAt(s.game) - yawAt(before);
			turned += std::fabs(turn);
			wrong += std::fabs(s.viewRight - turn);
			++turns;
		}
		before = s.game;
	}
	char detail[420];
	std::snprintf(detail, sizeof(detail), "%.4f radians on average, off by %.4f, %d pictures", turns ? turned / turns : 0.0, turns ? wrong / turns : 0.0, turns);
	Check("the view's turns are seen", turns > 12 && turned > 0.0 && wrong < turned * 0.1, detail);

	double age = 0.0, perCount = 0.0;
	if (const size_t at = said.find(mark); at != std::string::npos)
		sscanf_s(said.c_str() + at + mark.size(), "%lf ms before in it, a count turns the view by %lf", &age, &perCount);
	// The mouse is as old as the game made it, its last move was then, and what the machine took to get the picture to the front, by the
	// time that the front gives it
	double is = 0.0, last = 0.0;
	int pictures = 0;
	const auto frames = Record(record);
	for (size_t i = frames.size(); i-- > 0 && pictures < 60;)
	{
		if (frames[i].game == last)
			continue;
		last = frames[i].game;
		const auto after = std::find_if(game.shown.begin(), game.shown.end(), [&](const auto& p) { return p.at > last; });
		if (after == game.shown.begin())
			continue;
		is += last - std::prev(after)->began + kLookAge;
		++pictures;
	}
	const double late = game.hand ? game.hand->Late() : 0.0;
	is = is / (std::max)(pictures, 1) + late;
	std::snprintf(detail, sizeof(detail), "%.0f ms old and %.6f a count. It is %.0f and %.6f, %.1f of it since the last move", age, perCount, is, kLookPerCount, late);
	Check("how the view follows the mouse is found out", found && std::fabs(age - is) < 15.0 && std::fabs(perCount / kLookPerCount - 1.0) < 0.12, detail);
	if (!found)
	{
		CURSORINFO c{ sizeof(c) };
		GetCursorInfo(&c);
		std::printf("the cursor: flags %lu, handle %p\n", c.flags, static_cast<void*>(c.hCursor));
		return;
	}
	play(12);

	// The display is read all the while: a row of the wall and one through the panel
	struct Look
	{
		double at;
		std::vector<DWORD> wall, panel;
	};
	std::vector<Look> looks;
	std::atomic<bool> stop{ false };
	const int wallRow = static_cast<int>(game.height) * 3 / 10, panelRow = static_cast<int>(kLookPanel[1] + kLookPanel[3]) / 2;
	std::thread reader([&] {
		while (!stop)
		{
			Look l{ Now(), {}, {} };
			if (Row(window, wallRow, l.wall) && Row(window, panelRow, l.panel))
				looks.push_back(std::move(l));
			Sleep(19);
		}
	});
	const size_t from = Record(record).size();
	play(60);
	stop = true;
	reader.join();

	// By the host's own list
	std::vector<Shown> all = Record(record);
	all.erase(all.begin(), all.begin() + static_cast<ptrdiff_t>((std::min)(from, all.size())));
	double off = 0.0, left = 0.0, yaw = 0.0, yawBefore = 0.0;
	int n = 0, picture = 0;
	struct Turned
	{
		double at, yaw; // when the host showed the frame, and where it points
	};
	std::vector<Turned> turnedTo;
	std::string trail; // to go through it again: what is missing in a frame / what it was turned by, in thousandths of a radian
	for (const Shown& s : all)
	{
		if (s.picture != picture)
		{
			yawBefore = picture ? yaw : yawAt(s.game);
			yaw = yawAt(s.game);
			picture = s.picture;
		}
		const double drawn = yawBefore + (yaw - yawBefore) * s.frame / s.frames, want = game.hand->At(s.shown) * kLookPerCount;
		turnedTo.push_back({ s.shown, drawn + s.right });
		off += std::fabs(want - drawn);
		left += std::fabs(want - drawn - s.right);
		++n;
		char step[40];
		std::snprintf(step, sizeof(step), " %.0f/%.0f", (want - drawn) * 1000.0, s.right * 1000.0);
		if (trail.size() < 1200u)
			trail += step;
	}
	// The mouse in a picture is as old as it was made to be and what the machine took to get the picture to the front
	double youngest = 1e9, oldest = 0.0;
	for (size_t i = game.shown.size() - (std::min)(game.shown.size(), size_t{ 60u }); i < game.shown.size(); ++i)
	{
		youngest = (std::min)(youngest, game.shown[i].at - game.shown[i].began + kLookAge);
		oldest = (std::max)(oldest, game.shown[i].at - game.shown[i].began + kLookAge);
	}
	std::printf("the mouse in a picture is %.0f to %.0f ms old. missing/turned:%s\n", youngest, oldest, trail.c_str());
	std::snprintf(detail, sizeof(detail), "%.4f radians off on average instead of %.4f, %d frames", n ? left / n : 0.0, n ? off / n : 0.0, n);
	CURSORINFO cursor{ sizeof(cursor) };
	GetCursorInfo(&cursor); // Frame Warp pauses while there is one
	Check("frames are turned to where the mouse points", n > 60 && left < off * 0.45,
		detail + std::string(n > 60 && left < off * 0.45 ? "" : ", " + InFront(window) + ", the cursor's flags are " + std::to_string(cursor.flags)));

	// By what is on the display. Only a frame that isn't a blend of two has one direction to be found, and that is the one of a frame which the host
	// showed a moment ago. How long it stays there and what the desktop takes to get it there is this machine's: it counts against where the mouse
	// pointed when the frame was shown, not when somebody looked
	const auto value = [](DWORD p) { return (static_cast<float>((p >> 16) & 255u) - 16.0f) / 224.0f; };
	const int w = static_cast<int>(game.width);
	double seen = 0.0, best = 0.0, seenLate = 0.0, bestLate = 0.0, longAgo = 0.0;
	int sharp = 0, told = 0, panels = 0, still = 0;
	for (const Look& l : looks)
	{
		const double want = game.hand->At(l.at) * kLookPerCount;
		double least = 1e9, at = 0.0;
		for (double y = want - 0.3; static_cast<int>(l.wall.size()) == w && y < want + 0.3; y += 0.004)
		{
			double sum = 0.0;
			for (int x = w / 4; x < w * 3 / 4; ++x)
				sum += std::fabs(value(l.wall[static_cast<size_t>(x)]) - LookWall(x, wallRow, game.width, game.height, y));
			if (sum < least)
			{
				least = sum;
				at = y;
			}
		}
		if (least < 0.06 * w / 2)
		{
			++sharp;
			seenLate += std::fabs(at - want);
			bestLate += std::fabs(yawAt(l.at) - want);
			const Turned* is = nullptr;
			for (const Turned& t : turnedTo)
				if (t.at <= l.at && t.at > l.at - 150.0 && (!is || std::fabs(t.yaw - at) <= std::fabs(is->yaw - at)))
					is = &t;
			if (is && std::fabs(is->yaw - at) < 0.008)
			{
				const double then = game.hand->At(is->at) * kLookPerCount;
				++told;
				seen += std::fabs(at - then);
				best += std::fabs(yawAt(is->at) - then);
				longAgo += l.at - is->at;
			}
		}
		if (static_cast<int>(l.panel.size()) != w)
			continue;
		double change = 0.0;
		int count = 0;
		for (int x = static_cast<int>(kLookPanel[0]) + 6; x < static_cast<int>(kLookPanel[2]) - 6; ++x, ++count)
			change += std::fabs(value(l.panel[static_cast<size_t>(x)]) - LookPattern((x + 0.5) / 5.0, (panelRow + 0.5) / 5.0));
		++panels;
		still += change < 0.1 * count;
	}
	std::snprintf(detail, sizeof(detail), "%d of %d looks at a single picture, %d as the host turned it %.0f ms before: %.4f radians off the mouse then, the game's newest "
		"picture is %.4f. When looked at %.4f and %.4f", sharp, static_cast<int>(looks.size()), told, told ? longAgo / told : 0.0, told ? seen / told : 0.0,
		told ? best / told : 0.0, sharp ? seenLate / sharp : 0.0, sharp ? bestLate / sharp : 0.0);
	if (sharp < 12)
		NotRun("the display shows where the mouse points", detail);
	else
		Check("the display shows where the mouse points", told * 2 >= sharp && seen < best * 0.4, detail);
	Check("the interface stands still", panels > 0 && still * 10 > panels * 8, std::to_string(still) + " of " + std::to_string(panels) + " looks");
}

// What the host needs from one picture to the next, while there is always one waiting
double HostsTime(const std::vector<Shown>& all)
{
	std::vector<double> cost;
	double last = 0.0;
	for (size_t i = all.size() / 2u; i < all.size(); ++i)
		if (all[i].frame == all[i].frames)
		{
			if (last != 0.0)
				cost.push_back(all[i].ready - last);
			last = all[i].ready;
		}
	std::sort(cost.begin(), cost.end());
	return cost.empty() ? 0.0 : cost[cost.size() / 2u];
}

// How far they are from their mean, in per cent of it
double Uneven(const std::vector<double>& v)
{
	double mean = 0.0, off = 0.0;
	for (double d : v)
		mean += d / static_cast<double>(v.size());
	for (double d : v)
		off += std::fabs(d - mean) / static_cast<double>(v.size());
	return v.empty() ? 0.0 : off / mean * 100.0;
}

// The game shows every picture twice, as one that is held to 30 on a display with 60 does: the frames go between those that differ
void TwiceChecks(const std::vector<Shown>& all, int pictures)
{
	int groups = 0, whole = 0, generated = 0, last = 0;
	for (const Shown& s : all)
	{
		generated += s.frame < s.frames;
		if (s.frame != 1)
			continue;
		if (last != 0)
		{
			++groups;
			whole += s.picture - last == 2;
		}
		last = s.picture;
	}
	const std::string detail = std::to_string(whole) + " of " + std::to_string(groups) + " are two after the last, " + std::to_string(generated) + " generated frames, " +
		std::to_string(pictures) + " pictures of the game";
	Check("a picture that is shown twice counts once", groups * 5 > pictures * 2 && whole * 10 > groups * 8, detail);
	Check("there is a frame between those that differ", generated * 10 > pictures * 4 && generated * 10 < pictures * 6, detail);
}

// A rate of its own, which the game's isn't a part of. As low as this, there are two frames at most for a picture of a game that is still quick enough
// for the pacer: that many are made on every machine, more only where the host has the time (FrameBudget)
constexpr int kSteadyFps = 7;
void SteadyChecks(const std::vector<Shown>& all)
{
	constexpr double kApart = 1000.0 / kSteadyFps;
	std::vector<double> apart, games, behind;
	double game = 0.0, before = 0.0;
	int picture = 0, last = 0, own = 0;
	for (size_t i = 0u; i < all.size(); ++i)
	{
		const Shown& s = all[i];
		if (i != 0u)
			apart.push_back(s.shown - all[i - 1u].shown);
		if (s.picture != picture)
		{
			last = picture;
			before = game;
			picture = s.picture;
			game = s.game;
			if (last + 1 == picture)
				games.push_back(game - before);
		}
		if (last + 1 != picture)
			continue; // of the picture before nothing was shown, so there is no line about it
		behind.push_back(s.shown - (before + s.share * (game - before)));
		own += s.share >= 1.0;
	}
	if (apart.size() < 30u || behind.size() < 15u)
	{
		Check("frames come at a steady rate", false, "too few: " + std::to_string(all.size()));
		return;
	}
	double mean = 0.0, delay = 0.0, off = 0.0, period = 0.0;
	for (double a : apart)
		mean += a / static_cast<double>(apart.size());
	for (double g : games)
		period += g / static_cast<double>(games.size());
	for (double b : behind)
		delay += b / static_cast<double>(behind.size());
	for (double b : behind)
		off += std::fabs(b - delay) / static_cast<double>(behind.size());
	char detail[200];
	std::snprintf(detail, sizeof(detail), "%.2f ms apart instead of %.2f, uneven by %.1f %%, the game's by %.1f %%", mean, kApart, Uneven(apart), Uneven(games));
	Check("frames come at a steady rate", std::fabs(mean / kApart - 1.0) < 0.015 && Uneven(apart) < 6.0, detail);
	// The game's pictures come up to 0.06 of their distance too early or too late, and the pacer goes by their beat: that's about 0.07 of it on
	// average. Frames that are made for other moments than theirs would be 0.25 off
	std::snprintf(detail, sizeof(detail), "%.0f ms behind the game, %.1f ms more or less at %.0f ms from picture to picture, %d of %d are the game's own", delay, off, period, own,
		static_cast<int>(behind.size()));
	Check("a frame shows the moment it is shown for", off < 0.12 * period, detail);
}

// The latency test, against when the mouse's moves got to this game and when the host showed the first frame with them
template <class Until>
void LatencyChecks(HWND window, LookGame11& game, const std::wstring& hostLog, const std::wstring& record, const Until& until)
{
	const char* const name = "the latency from the mouse is measured";
	game.Follow(window);
	SetForegroundWindow(window);
	until(1000.0, [] { return false; });
	if (GetForegroundWindow() != window)
	{
		NotRun(name, "the window can't have the focus here");
		return;
	}
	game.moved.clear();
	INPUT in{};
	in.type = INPUT_KEYBOARD;
	in.ki.wVk = kLatencyKey;
	SendInput(1, &in, sizeof(in));
	const double held = Now() + 300.0;
	until(600.0, [&] { return Now() > held; });
	in.ki.dwFlags = KEYEVENTF_KEYUP;
	SendInput(1, &in, sizeof(in));
	const std::string mark = "host: latency ";
	const bool done = until(120000.0, [&] { return Count(Text(hostLog), mark.c_str()) == 1u || Count(Text(hostLog), "latency couldn't be tested") == 1u; });
	until(1500.0, [] { return false; }); // its last frames get into the record
	const std::string said = Text(hostLog);
	double mean = 0.0, least = 0.0, most = 0.0, pictures = 0.0;
	int moves = 0;
	if (const size_t at = said.find(mark); at != std::string::npos)
		sscanf_s(said.c_str() + at + mark.size(), "%lf ms from the mouse to our call for the first frame with it, %lf to %lf, %d moves. %lf ms", &mean, &least, &most, &moves, &pictures);
	const std::vector<Shown> all = Record(record);
	double is = 0.0, isPictures = 0.0;
	int n = 0;
	for (const auto& [mouse, picture] : game.moved)
	{
		const auto first = std::find_if(all.begin(), all.end(), [at = picture](const Shown& s) { return s.game >= at - 0.5; });
		if (first == all.end())
			continue;
		is += first->shown - mouse;
		isPictures += picture - mouse;
		++n;
	}
	is /= (std::max)(n, 1);
	isPictures /= (std::max)(n, 1);
	char detail[240];
	std::snprintf(detail, sizeof(detail), "%.0f ms, %.0f to %.0f in %d moves, %.0f of them until the game shows its picture. It is %.0f and %.0f in %d", mean, least, most, moves, pictures, is,
		isPictures, n);
	Check(name, done && moves == 20 && n >= 20 && std::fabs(mean - is) < 0.08 * is + 4.0 && std::fabs(pictures - isPictures) < 0.08 * isPictures + 4.0, detail);
}

// "Record a test", a fifth as long as it is for a player: one file with everything, that Windows' own tar unpacks
template <class Until>
void TestChecks(HWND window, LookGame11& game, const std::wstring& folder, const std::wstring& hostLog, const Until& until)
{
	const char* const name = "a test is recorded into one file";
	SetForegroundWindow(window);
	until(1000.0, [] { return false; });
	if (GetForegroundWindow() != window)
	{
		NotRun(name, "the window can't have the focus here");
		return;
	}
	INPUT in{};
	in.type = INPUT_KEYBOARD;
	in.ki.wVk = kTestKey;
	SendInput(1, &in, sizeof(in));
	const double held = Now() + 300.0;
	until(600.0, [&] { return Now() > held; });
	in.ki.dwFlags = KEYEVENTF_KEYUP;
	SendInput(1, &in, sizeof(in));
	const std::string mark = "host: the test is in ";
	game.hand = std::make_unique<Hand>(1.0); // looks around: a picture that stands still gets no frames
	until(120000.0, [&] { const std::string said = Text(hostLog); return Count(said, mark.c_str()) + Count(said, "the test is over before its end") + Count(said, "test couldn't be written") != 0u; });
	game.Follow(window);
	const std::string said = Text(hostLog);
	const size_t at = said.find(mark);
	if (at == std::string::npos)
	{
		const size_t why = said.find("the test is over before its end");
		Check(name, false, why == std::string::npos ? "it never ended" : said.substr(why, 100u));
		return;
	}
	const std::string file = said.substr(at + mark.size(), said.find_first_of("\r\n", at) - at - mark.size());
	const std::wstring to = folder + L"test-unpacked";
	CreateDirectoryW(to.c_str(), nullptr);
	std::wstring line = L"tar.exe -xf \"" + folder + std::wstring(file.begin(), file.end()) + L"\" -C \"" + to + L"\"";
	STARTUPINFOW si{};
	si.cb = sizeof(si);
	PROCESS_INFORMATION pi{};
	DWORD code = ~0u;
	if (CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi))
	{
		WaitForSingleObject(pi.hProcess, 30000u);
		GetExitCodeProcess(pi.hProcess, &code);
		CloseHandle(pi.hThread);
		CloseHandle(pi.hProcess);
	}
	const std::string report = Text(to + L"\\test.txt"), frames = Text(to + L"\\frames.csv"), log = Text(to + L"\\XeMFG-Standalone.log"), ini = Text(to + L"\\XeMFG-Standalone.ini");
	std::printf("%s", report.c_str());
	size_t rows = 0u;
	for (const char* const row : { "\noff ", "\n2x ", "\n3x ", "\n4x " })
		rows += Count(report, row) == 3u ? 1u : 0u; // twice, and both together
	double four = 0.0, off = 0.0;
	if (const size_t both = report.find("Both times together"); both != std::string::npos)
	{
		sscanf_s(report.c_str() + (std::min)(report.find("\noff ", both), report.size() - 1u), "\noff %lf", &off);
		sscanf_s(report.c_str() + (std::min)(report.find("\n4x ", both), report.size() - 1u), "\n4x %lf", &four);
	}
	// "1x in fact" is right where the processor couldn't keep up and every other picture went without its frames. It's wrong where they were shown
	size_t untrue = 0u;
	for (size_t place = report.find(" in fact)"); place != std::string::npos; place = report.find(" in fact)", place + 1u))
	{
		unsigned asked = 1u;
		double shown = 0.0, played = 0.0;
		const std::string row = report.substr(report.rfind('\n', place) + 1u, 60u);
		untrue += sscanf_s(row.c_str(), "%ux %lf %lf", &asked, &shown, &played) != 3 || shown > (asked - 0.4) * played ? 1u : 0u;
	}
	char detail[200];
	std::snprintf(detail, sizeof(detail), "tar says %lu, %zu of 4 kinds of rows, %.1f frames a second at 4x and %.1f without, %zu bytes of frames, %zu of the log", code, rows, four, off, frames.size(), log.size());
	Check(name, code == 0u && rows == 4u && untrue == 0u && four > off && off > 1.0 && Count(frames, "\n") > 50u && ini.find("[Standalone]") != std::string::npos &&
		log.find("XeMFG standalone") != std::string::npos, detail); // the front's: the host's lines are in a file of their own here
	char user[256]{};
	GetEnvironmentVariableA("USERNAME", user, sizeof(user));
	Check("the log of the time before is in it", Text(to + L"\\XeMFG-Standalone.previous.log").find(kLogBefore) == 0u);
	const auto has = [&](const std::string& text) { return user[0] && text.find(std::string("\\") + user + "\\") != std::string::npos; };
	Check("nobody's name is in it", !has(report) && !has(frames) && !has(log) && !has(ini), user);
}

// The file with the measurements, against the record of the same frames and the game's own clock
void MeasureChecks(const std::wstring& folder, const std::vector<Shown>& all)
{
	{
		std::ofstream out((folder + L"played.csv").c_str()); // the clock that a picture's time is compared with, to look at if one is off
		out << "back_ms,x\n" << std::fixed;
		for (const Played& p : gPlayed)
			out << p.back << ',' << p.x << '\n';
	}
	WIN32_FIND_DATAW found{};
	const HANDLE find = FindFirstFileW((folder + kMeasured).c_str(), &found);
	if (find != INVALID_HANDLE_VALUE)
		FindClose(find);
	std::istringstream in(find != INVALID_HANDLE_VALUE ? Text(folder + found.cFileName) : std::string{});
	std::string line;
	std::getline(in, line);
	const std::vector<std::string> want{ "FrameType", "FrameTime", "CPUBusy", "CPUWait", "DisplayedTime", "AnimationError", "MsBetweenPresents", "CPUStartTime",
		"GPUFrequency", "GPUPowerPercent", "GPUTemperature", "GameMemoryInRamMB" };
	std::vector<size_t> column(want.size(), 0u);
	size_t columns = 0u;
	std::istringstream head(line);
	for (std::string one; std::getline(head, one, ','); ++columns)
		for (size_t i = 0u; i < want.size(); ++i)
			if (one == want[i])
				column[i] = columns;
	int own = 0, generated = 0, bad = 0, timed = 0, displayed = 0, card = 0; // card: the lines with a reading of the graphics card
	double apart = 0.0, error = 0.0;
	std::string which; // of the first ones that are wrong
	const auto wrong = [&](bool is, const char* what, double a, double b) {
		if (is && bad++ < 4)
			which += std::string(which.empty() ? ": " : ", ") + what + " " + std::to_string(a) + " and " + std::to_string(b);
	};
	struct Line
	{
		bool own;
		double start, frame; // below 0: not known
	};
	std::vector<Line> file;
	std::vector<double> times;
	while (std::getline(in, line))
	{
		std::vector<std::string> v;
		std::istringstream row(line);
		for (std::string one; std::getline(row, one, ',');)
			v.push_back(one);
		if (v.size() != columns)
		{
			wrong(!in.eof(), "columns", static_cast<double>(v.size()), static_cast<double>(columns)); // the last one may be on its way
			continue;
		}
		const auto value = [&](size_t i) { return v[column[i]] == "NA" ? 0.0 : std::atof(v[column[i]].c_str()); };
		const auto known = [&](size_t i) { return v[column[i]] == "NA" ? -1.0 : std::atof(v[column[i]].c_str()); };
		(v[column[0]] == "Application" ? own : generated)++;
		file.push_back({ v[column[0]] == "Application", known(7), known(1) });
		apart += value(6);
		card += known(8) >= 0.0 || known(9) >= 0.0 || known(10) >= 0.0 ? 1 : 0;
		wrong(known(8) == 0.0 || known(10) == 0.0, "a clock or a temperature of nothing", known(8), known(10)); // what isn't known is NA
		if (v[column[1]] != "NA")
		{
			++timed;
			times.push_back(value(1));
			wrong(std::fabs(value(1) - value(2) - value(3)) > 0.001 || value(2) < 0.0 || value(3) < 0.0, "a picture's parts", value(1), value(2) + value(3));
		}
		displayed += v[column[4]] != "NA";
		error += std::fabs(value(5));
	}
	std::sort(times.begin(), times.end());
	const double usual = times.empty() ? 0.0 : times[times.size() / 2u];
	// Which of the game's pictures each line is. A picture starts where the call for the one before came back, which the game has written down
	// too: the pictures come irregularly, so there is only one place where all the starts of the file fit in
	std::vector<Line> starts;
	for (const Line& l : file)
		if (l.own && l.start >= 0.0)
			starts.push_back(l);
	std::vector<size_t> is(starts.size(), 0u);
	double off = 1.0e9, furthest = 0.0;
	for (size_t from = 0u; from < gPlayed.size() && !starts.empty(); ++from)
	{
		std::vector<size_t> at(starts.size(), from);
		double sum = 0.0, most = 0.0;
		for (size_t i = 0u, k = from; i < starts.size() && sum < off; ++i)
		{
			const double t = gPlayed[from].back + starts[i].start - starts[0].start;
			// Each is another picture than the one before, however near they are: where Windows ran something else for 10 ms between the front's look
			// at the clock and the game's own, two starts were taken for the same picture (Standalone 242)
			if (i != 0u && k + 1u < gPlayed.size())
				++k;
			while (k + 1u < gPlayed.size() && std::fabs(gPlayed[k + 1u].back - t) <= std::fabs(gPlayed[k].back - t))
				++k;
			at[i] = k;
			const double d = std::fabs(gPlayed[k].back - t);
			sum += d;
			most = (std::max)(most, d);
		}
		if (sum < off)
			off = sum, furthest = most, is = at;
	}
	off /= static_cast<double>((std::max)(starts.size(), size_t{ 1u }));
	// So a picture's time has to be known, and right, if the next one of the game's got to the host. If that one isn't in the file although it
	// did, it was the same picture again, which isn't shown. If the time isn't known, the next one didn't get there: the host was still busy
	int without = 0, unexplained = 0;
	for (size_t i = 0u; i + 1u < starts.size(); ++i)
	{
		const size_t one = is[i], next = is[i + 1u];
		wrong(next <= one, "the order", static_cast<double>(one), static_cast<double>(next));
		if (starts[i].frame < 0.0)
		{
			++without;
			unexplained += next == one + 1u;
			continue;
		}
		const double took = one + 1u < gPlayed.size() ? gPlayed[one + 1u].back - gPlayed[one].back : -1.0;
		// The game looks at its clock behind the front. For how long is known where a line of the file starts, but not at the end of a picture that isn't shown, so
		// that may be later by as much as Windows takes for something else: 0.03 ms in Standalone 332, and 10 ms in 242
		const double near_ = 2.0 * furthest + 0.01, late = next == one + 1u ? near_ : near_ + 10.0;
		wrong(took < 0.0 || starts[i].frame - took > near_ || took - starts[i].frame > late, next == one + 1u ? "a picture's time" : "the time of a picture before one that isn't shown", starts[i].frame, took);
		if (next == one + 1u)
			wrong(std::fabs(starts[i].start + starts[i].frame - starts[i + 1u].start) > 0.001, "the next start", starts[i].start + starts[i].frame, starts[i + 1u].start);
		else // is[] counts by the call before, so the picture that is missing is one further
			unexplained += one + 2u >= gPlayed.size() || gPlayed[one + 2u].x != gPlayed[one + 1u].x;
	}
	// And both from the first line to the last one there is in both: the same kinds of frames, over the same time
	double shown = 0.0, first[2]{}, last[2]{};
	const auto lines = (std::min)(all.size(), file.size());
	bool any = false;
	for (size_t i = 0u; i < lines; ++i)
	{
		if (i != 0u)
			shown += all[i].shown - all[i - 1u].shown;
		const bool picture = all[i].frame == all[i].frames;
		wrong(picture != file[i].own, "the kind of frame", static_cast<double>(i), picture ? 1.0 : 0.0);
		if (!picture || file[i].start < 0.0)
			continue;
		last[0] = file[i].start;
		last[1] = all[i].game;
		if (!any)
			first[0] = last[0], first[1] = last[1];
		any = true;
	}
	const double inFile = last[0] - first[0], inRecord = last[1] - first[1];
	char detail[1000];
	std::snprintf(detail, sizeof(detail), "%d of the game's and %d generated, %d wrong%s. The game's take %.2f ms, %.3f ms from its own clock, %.3f at most. %d aren't known, %d lack without a reason. "
		"All of them %.0f ms by the file and %.0f by the record, all frames %.0f and %.0f ms", own, generated, bad, which.c_str(), usual, off, furthest, without, unexplained, inFile, inRecord, apart, shown);
	Check("the file with the measurements agrees with the record", columns == 28u && own > 20 && generated > 20 && bad == 0 && timed > 10 && unexplained == 0 && off < 1.0 &&
		std::fabs(inFile - inRecord) < 2.0 * usual + 0.01 * inRecord && std::fabs(apart - shown) < 0.02 * shown, detail);
	if (card == 0)
		NotRun("the graphics card's readings are in the file", "WARP has none");
	else
		Check("the graphics card's readings are in the file", card * 2 > own + generated, std::to_string(card) + " of " + std::to_string(own + generated) + " frames");
	if (displayed == 0)
		NotRun("the display's times are known", "DXGI tells none here");
	else
	{
		std::snprintf(detail, sizeof(detail), "of %d of %d frames, motion off by %.2f ms on average", displayed, own + generated, error / displayed);
		Check("the display's times are known", displayed * 2 > own + generated, detail);
	}
}

// What a run wrote, under that run's name: the next one writes over it, and CI puts the files of all folders into one
void Keep(const wchar_t* api)
{
	const std::wstring to = Folder() + api + (sizeof(void*) == 8u ? L"_64_" : L"_32_");
	const bool outside = std::wcscmp(api, L"outside") == 0;
	const std::wstring from = outside ? Folder() + L"outside\\" : Folder();
	std::vector<std::wstring> files{ L"record.csv", L"played.csv", L"motion.csv", L"jitter.csv", L"host.log", outside ? L"XeMFG-Outside.log" : L"XeMFG-Standalone.log" };
	WIN32_FIND_DATAW found{};
	if (const HANDLE find = FindFirstFileW((from + kMeasured).c_str(), &found); find != INVALID_HANDLE_VALUE)
	{
		files.push_back(found.cFileName);
		FindClose(find);
	}
	for (const std::wstring& f : files)
		if (CopyFileW((from + f).c_str(), (to + f).c_str(), FALSE) && outside) // or it would take the place of this folder's own
			for (int i = 0; i < 50 && !DeleteFileW((from + f).c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND; ++i)
				Sleep(100); // its host may still be at its last lines
}

// The same program with another game. There is one host to a process, so this has its own
int Another(const wchar_t* api, double seconds, const wchar_t* name = nullptr)
{
	wchar_t path[MAX_PATH]{}, line[MAX_PATH + 64]{};
	GetModuleFileNameW(nullptr, path, MAX_PATH);
	if (name)
	{
		const std::wstring copy = Folder() + name;
		Check("the program has the bridge's name", CopyFileW(path, copy.c_str(), FALSE) != FALSE);
		wcscpy_s(path, copy.c_str());
	}
	std::swprintf(line, std::size(line), L"\"%ls\" %ls %.0f", path, api, seconds);
	STARTUPINFOW si{};
	si.cb = sizeof(si);
	si.dwFlags = STARTF_USESTDHANDLES;
	si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
	si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
	si.hStdError = GetStdHandle(STD_ERROR_HANDLE);
	PROCESS_INFORMATION pi{};
	DWORD code = 1u;
	std::fflush(stdout);
	if (CreateProcessW(path, line, nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi))
	{
		if (WaitForSingleObject(pi.hProcess, 360000u) != WAIT_OBJECT_0)
			TerminateProcess(pi.hProcess, 1u);
		WaitForSingleObject(pi.hProcess, INFINITE);
		GetExitCodeProcess(pi.hProcess, &code);
		CloseHandle(pi.hThread);
		CloseHandle(pi.hProcess);
	}
	if (code != 0u)
		for (const wchar_t* log : { L"XeMFG-Standalone.log", L"host.log", L"outside\\XeMFG-Outside.log", L"outside\\host.log" })
		{
			const std::string text = Text(Folder() + log);
			std::printf("exit code %lu, the end of %ls:\n%s\n", code, log, text.substr(text.size() > 6000u ? text.find('\n', text.size() - 6000u) + 1u : 0u).c_str());
		}
	Keep(api);
	return code > 100u ? 1 : static_cast<int>(code);
}

#include "waits_checks.h"
} // namespace

#ifdef _M_X64
#include "upscale_checks.h"
#include "steady_checks.h"
#include "clean_checks.h"
#include "edge_checks.h"
#include "frayxel_checks.h"
#include "vmotion_checks.h"
#include "warp_checks.h"
#include "hold_checks.h"
#include "trial_checks.h"
#include "target_checks.h"
#include "driver_events_checks.h"
#endif
#include "held_checks.h"

int main(int argc, char** argv)
{
	SetUnhandledExceptionFilter(&Crash);
	std::string api = argc > 1 ? argv[1] : "d3d11";
	// The same game with its frames made on another graphics card (src/standalone/TwoCards.h). WARP is the only one here, so it is both of them: what this shows is
	// that every picture gets there whole and in its turn, not how long that takes
	const bool cards = api.size() > 6u && api.compare(api.size() - 6u, 6u, "_cards") == 0;
	if (cards)
		api.resize(api.size() - 6u);
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_TWO_CARDS", nullptr);
	const double seconds = argc > 2 ? std::atof(argv[2]) : 6.0;
	if (api == "d3d11" && sizeof(void*) == 8u && !cards)
		gFailed += Another(L"d3d11twice", seconds) + Another(L"d3d11steady", seconds) + Another(L"d3d11slow", seconds) + Another(L"d3d11overlaid", seconds) + Another(L"outside", seconds) + Another(L"d3d11waits", seconds) + Another(L"d3d11waitsoff", seconds);
	if (api == "d3d11scene" && sizeof(void*) == 8u && !cards)
		gFailed += Another(L"d3d11scene_cards", seconds) + Another(L"d3d11taa", seconds) + Another(L"unity11", seconds, L"UnityUpscalerBridge-test.exe");
	if (api == "d3d12scene" && sizeof(void*) == 8u && !cards)
		gFailed += Another(L"d3d12scene_cards", seconds) + Another(L"unity12", seconds, L"UnityUpscalerBridge-test.exe") + Another(L"d3d12built", seconds) + Another(L"d3d12queues", seconds) + Another(L"d3d12two", seconds) + Another(L"d3d12camera", seconds) +
			Another(L"vulkan", seconds) + Another(L"dxvk", seconds) + Another(L"vulkanwaits", seconds);
	if (api == "d3d12" && sizeof(void*) == 8u && !cards)
		for (const wchar_t* const other : { L"d3d12noxefg", L"d3d12xefgfails", L"d3d12ahead", L"d3d12waits", L"sr_xess", L"sr_fsr3", L"sr_fsr4", L"sr_fsr4shaders" })
			gFailed += Another(other, seconds);
	if ((api == "d3d9" || api == "d3d9ex") && !cards)
		gFailed += Another(api == "d3d9" ? L"d3d9interface" : L"d3d9exinterface", seconds);
	if (api == "d3d8" && !cards)
		gFailed += Another(L"d3d8interface", seconds) + Another(L"d3d8full", seconds);
	if (api == "d3d9" && !cards)
		gFailed += Another(L"d3d9interface_cards", seconds);
	if (cards)
		SetEnvironmentVariableW(L"XEMFG_STANDALONE_TWO_CARDS", L"1");
	// From outside: this process is only the game, and XeMFG-Host.exe has a folder of its own, with WARP beside it
	const bool outside = api == "outside";
	const std::wstring tests = Folder(), folder = outside ? tests + L"outside\\" : tests, record = folder + L"record.csv",
		log = folder + (outside ? L"XeMFG-Outside.log" : L"XeMFG-Standalone.log"), hostLog = folder + L"host.log";
	if (outside)
	{
		CreateDirectoryW(folder.c_str(), nullptr);
		for (const auto& [from, to] : { std::pair{ L"XeMFG-Host.exe", L"XeMFG-Host.exe" }, std::pair{ L"dlssg_to_xefg_intel_is_better.dll", L"dlssg_to_xefg_intel_is_better.dll" },
				 std::pair{ L"XeMFG-Standalone.ini", L"XeMFG-Standalone.ini" }, std::pair{ L"warp\\x64\\d3d10warp.dll", L"d3d10warp.dll" } })
			CopyFileW((tests + from).c_str(), (folder + to).c_str(), FALSE);
	}
	for (const auto& f : { record, log, hostLog }) // the host of the game before this one may still be at its last lines
		for (int i = 0; i < 100 && !DeleteFileW(f.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND; ++i)
			Sleep(100);
	const bool two = api == "d3d12two", never = api == "d3d12noxefg" || two, fails = api == "d3d12xefgfails"; // XeFG: Frayxel takes over
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_TEST", never ? L"2" : fails ? L"3" : L"1");
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_RECORD", record.c_str());
	// A game that waits for its swap chain (waits_checks.h): held to the display's rate in Direct3D 11, by LowLatency in the others
	const bool vulkanWaits = api == "vulkanwaits", waitsOff = api == "d3d11waitsoff", queues = api == "d3d11waits" || waitsOff || api == "d3d12waits", kept = api == "d3d12waits" || vulkanWaits;
	gChainFlags = queues ? static_cast<UINT>(DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) : 0u;
	const bool taa = api == "d3d11taa", vulkan = api == "vulkan" || api == "dxvk" || vulkanWaits, scene = (vulkan && !vulkanWaits) || api == "d3d11scene" || api == "d3d12scene" || api == "d3d12queues" || api == "d3d12camera" || two, latches = api == "d3d11looklate", looking = api == "d3d11look" || latches, twice = api == "d3d11twice", steady = api == "d3d11steady", slowly = api == "d3d11slow", laid = api == "d3d11overlaid",
		overlaid = api == "d3d8interface" || api == "d3d9interface" || api == "d3d9exinterface" || api == "d3d10interface" || api == "openglinterface", waits = api == "d3d12ahead", unity = api == "unity11" || api == "unity12", within = api == "d3d12built";
	// The scene feed only believes motion vectors after comparing 2000 places of a picture, one in 8 x 8 pixels
	const UINT startWidth = scene || unity || within ? 800u : taa ? 576u : 320u, startHeight = scene || unity || within ? 450u : taa ? 324u : 200u;
	const auto set = [&](const wchar_t* key, const std::wstring& value) { WritePrivateProfileStringW(L"Standalone", key, value.c_str(), (folder + L"XeMFG-Standalone.ini").c_str()); };
	const auto setFeed = [&](const wchar_t* key, const wchar_t* value) { WritePrivateProfileStringW(L"SceneFeed", key, value, (folder + L"XeMFG-Standalone.ini").c_str()); };
	set(L"SceneData", scene || taa || unity || within ? L"1" : L"0");
	set(L"FindInterface", overlaid ? L"1" : L"0");
	set(L"HideQueue", api == "d3d12" || api == "d3d9exinterface" ? L"1" : L"0"); // an overlay looks for the game's queue there
	// Before a game's vectors are proven the search would take WARP so long that the time for that runs out
	set(L"FindMovers", api == "d3d12camera" ? L"1" : L"0");
	// The game's vectors are checked by what the host finds in the pictures, and by what Frayxel does
	set(L"TwoMotions", api == "d3d12queues" || two ? L"1" : L"0");
	set(L"SsgiNormals", api == "d3d11scene" || api == "d3d12scene" ? L"2" : L"0"); // 2: whatever engine it is
	set(L"FrameWarp", looking ? L"1" : L"0");
	set(L"WarpLate", latches ? L"1" : L"0");
	set(L"TargetFps", std::to_wstring(steady ? kSteadyFps : 0));
	set(L"Multiplier", never ? L"4" : L"2"); // Frayxel's frames in pairs
	set(L"FrayxelPairs", never ? L"2" : L"1");
	// This game is slow itself on a software renderer, under ten pictures a second, and has its frames all the same but where that is what is tested
	set(L"LeastFps", slowly ? L"60" : L"0");
	set(L"SuperResolution", taa ? L"1" : L"0");
	setFeed(L"GameTaa", taa ? L"0" : L"1");
	setFeed(L"DlssMode", taa ? L"dlaa" : L"quality");
	wchar_t knownTaa[64]{};
	if (const auto code = taa ? TaaCode("TaaPs", "ps_5_0") : nullptr)
		std::swprintf(knownTaa, std::size(knownTaa), L"ps,%08x,0,1,2,4,uv,1,-1", known_taa::Crc32(code->GetBufferPointer(), code->GetBufferSize()));
	setFeed(L"KnownTaa", knownTaa);
	const std::wstring told = folder + L"jitter.csv";
	DeleteFileW(told.c_str());
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_JITTER", taa ? told.c_str() : nullptr);
	set(L"LowLatency", waits || kept ? L"1" : L"0");
	set(L"LimitToDisplay", api == "d3d11waits" || waitsOff ? L"1" : L"0");
	set(L"OneMorePicture", waitsOff ? L"0" : L"1");
	set(L"LatencyKey", std::to_wstring(looking ? kLatencyKey : 0));
	set(L"TestKey", std::to_wstring(looking ? kTestKey : 0));
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_TEST_TIME", L"0.2");
	set(L"MeasurementsFile", L"1");
	{
		WIN32_FIND_DATAW found{};
		const HANDLE find = FindFirstFileW((folder + kMeasured).c_str(), &found);
		for (BOOL more = find != INVALID_HANDLE_VALUE; more; more = FindNextFileW(find, &found))
			DeleteFileW((folder + found.cFileName).c_str());
		if (find != INVALID_HANDLE_VALUE)
			FindClose(find);
	}
	set(L"Notices", L"0"); // the pictures are looked at
	// The menu in another language, with Windows' own font (src/MenuLanguage.h). From outside the folder languages isn't there, as in an older package
	WritePrivateProfileStringW(L"XeMFG XMX", L"Language", L"vi", (folder + L"XeMFG-Standalone.ini").c_str());
	set(L"OutsideGpuPriority", outside ? L"1" : L"0");
	const std::wstring motion = folder + L"motion.csv";
	DeleteFileW(motion.c_str());
	DeleteFileW((folder + L"played.csv").c_str());
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_MOTION", scene || unity || within || overlaid ? motion.c_str() : nullptr);
	// The host leaves this game's vectors out and has a camera instead, which goes with the wall: the bar is what moves by itself (src/standalone/Movers.h)
	const bool camera = api == "d3d12camera";
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_PAN", camera ? std::to_wstring(kPan).c_str() : nullptr);
	std::printf("== %s%s, %d-bit\n", api.c_str(), cards ? ", the frames on another card" : "", static_cast<int>(sizeof(void*) * 8u));
	std::printf("WARP: %s\n", LoadLibraryW((tests + (sizeof(void*) == 8u ? L"warp\\x64\\d3d10warp.dll" : L"warp\\win32\\d3d10warp.dll")).c_str()) ? "the package's" : "Windows' own");

	// For the host in this process, before anything makes a device
	ComPtr<ID3D12Debug> debug;
	if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
		debug->EnableDebugLayer();
#ifdef VULKAN_GAME
	if (vulkan && !stand_in::Start()) // before the standalone's hooks are there: a driver doesn't draw with the game's Direct3D
	{
		Check("the test's Vulkan driver starts", false);
		return gFailed;
	}
#endif
#ifdef _M_X64
	if (api.rfind("sr_", 0) == 0)
	{
		const bool ends = api.size() > 5u && api.compare(api.size() - 5u, 5u, "_ends") == 0;
		if (ends)
			api.resize(api.size() - 5u);
		else // the game before this one, which ends with that upscaler
			(void)Another((std::wstring(api.begin(), api.end()) + L"_ends").c_str(), seconds);
		if (api == "sr_xess")
			upscale_checks::Other("XeSS", L"xess", xemfg_standalone::Sr::Xess, ends);
		else
			upscale_checks::Other(api == "sr_fsr3" ? "FSR 3" : api == "sr_fsr4" ? "FSR 4" : "FSR 4 with replaced shaders",
				api == "sr_fsr3" ? L"fsr3" : api == "sr_fsr4" ? L"fsr4" : L"fsr4shaders", xemfg_standalone::Sr::Fsr, ends);
		std::printf("== %d failed\n", gFailed);
		return gFailed;
	}
	if (api == "frayxel") // by itself, to try something
	{
		frayxel_checks::Run();
		vmotion_checks::Run();
		std::printf("== %d failed\n", gFailed);
		return gFailed;
	}
	if (api == "d3d12")
	{
		upscale_checks::Run(); // before the standalone's hooks are there
		steady_checks::Run();
		clean_checks::Run();
		edge_checks::Run();
		frayxel_checks::Run();
		vmotion_checks::Run();
		warp_checks::Run();
		hold_checks::Run();
		held_checks::Run();
		trial_checks::Run();
		target_checks::Run();
		driver_events_checks::Run();
	}
#endif

	const std::wstring previous = folder + L"XeMFG-Standalone.previous.log";
	if (looking) // a player's log of the time before
	{
		DeleteFileW(previous.c_str());
		std::ofstream(log.c_str(), std::ios::binary) << kLogBefore << std::string(2000u, '.');
	}
	if (!outside)
	{
		const HMODULE front = LoadLibraryW((folder + (sizeof(void*) == 8u ? L"XeMFG-Standalone64.asi" : L"XeMFG-Standalone32.asi")).c_str());
		const auto ready = front ? reinterpret_cast<int (*)()>(GetProcAddress(front, "XeMFG_StandaloneReady")) : nullptr;
		Check("the front loads and hooks", ready && ready() == 1, ready ? "" : "error " + std::to_string(GetLastError()));
		if (!ready)
			return 1;
	}
	if (looking)
		Check("the log of the time before is kept", Text(previous).find(kLogBefore) == 0u && Text(log).find(kLogBefore) == std::string::npos);
#ifdef _M_X64
	if (taa)
		Check("a game's own search for DLSS stays its own", Bridge::Finds() == nullptr);
	if (unity)
	{
		Check("the bridge finds no DLSS here as long as super resolution is off", Bridge::Finds() == nullptr);
		set(L"SuperResolution", L"1");
		Check("with it on it does", Bridge::Finds() == GetModuleHandleW(L"XeMFG-Standalone64.asi"));
	}
#endif

	WNDCLASSW wc{};
	wc.lpfnWndProc = DefWindowProcW;
	wc.hInstance = GetModuleHandleW(nullptr);
	wc.lpszClassName = L"StandaloneTest";
	RegisterClassW(&wc);
	SetProcessDPIAware();
	const HWND window = CreateWindowExW(WS_EX_TOPMOST, wc.lpszClassName, L"standalone_test", WS_POPUP | WS_VISIBLE, 40, 40, static_cast<int>(startWidth), static_cast<int>(startHeight),
		nullptr, nullptr, wc.hInstance, nullptr);
	SetForegroundWindow(window);
	LaidOverIt overlay;
	if (laid) // it is there before the game's first picture
	{
		overlay.Start();
		for (int i = 0; i < 200 && overlay.shown < 5u; ++i)
			Sleep(50);
	}
	std::unique_ptr<Game> game;
	DebugMessages* twelve = nullptr;
	Game12* plain = nullptr;
	Game8* eight = nullptr;
	Game9* nine = nullptr;
	GameGl* gl = nullptr;
	LookGame11* look = nullptr;
	SceneGame11* smoothed = nullptr;
	const char* missing = nullptr;
	if (api == "d3d12" || api == "d3d12waits" || waits || (never && !two) || fails)
	{
		auto g = std::make_unique<Game12>();
		twelve = plain = g.get();
		game = std::move(g);
	}
	else if (api == "d3d12scene" || api == "d3d12queues" || api == "d3d12camera" || two)
	{
		auto g = std::make_unique<SceneGame12>(api == "d3d12queues", camera);
		twelve = g.get();
		game = std::move(g);
	}
	else if (api == "d3d11" || api == "d3d11waits" || waitsOff || twice || steady || slowly || outside || laid)
		game = std::make_unique<Game11>();
	else if (api == "d3d11scene")
		game = std::make_unique<SceneGame11>();
	else if (taa)
	{
		auto g = std::make_unique<SceneGame11>(true);
		smoothed = g.get();
		game = std::move(g);
	}
#ifdef _M_X64
	else if (api == "unity11")
		game = std::make_unique<BridgeGame11>();
	else if (api == "unity12")
	{
		auto g = std::make_unique<BridgeGame12>();
		twelve = g.get();
		game = std::move(g);
	}
	else if (within)
	{
		auto g = std::make_unique<BuiltGame>();
		twelve = g.get();
		game = std::move(g);
	}
#endif
#ifdef VULKAN_GAME
	else if (vulkan)
	{
		auto g = std::make_unique<SceneGameVk>(api == "dxvk", vulkanWaits);
		twelve = g.get();
		missing = g->missing;
		game = std::move(g);
	}
#endif
	else if (looking)
	{
		auto g = std::make_unique<LookGame11>();
		look = g.get();
		game = std::move(g);
	}
	else if (api == "d3d10" || api == "d3d10interface")
		game = std::make_unique<Game10>(overlaid);
	else if (api == "opengl" || api == "openglinterface")
	{
		auto g = std::make_unique<GameGl>(overlaid);
		gl = g.get();
		game = std::move(g);
	}
	else if (api == "d3d8" || api == "d3d8interface" || api == "d3d8full")
	{
		auto g = std::make_unique<Game8>(overlaid, api == "d3d8full");
		eight = g.get();
		game = std::move(g);
	}
	else if (api == "d3d9" || api == "d3d9ex" || overlaid)
	{
		auto g = std::make_unique<Game9>(api.rfind("d3d9ex", 0) == 0, overlaid);
		nine = g.get();
		game = std::move(g);
	}
	if (vulkan && (!game || missing))
	{
		NotRun("the game starts", missing ? missing : "built without Vulkan's headers");
		return gFailed;
	}
	if (!game || !window || !game->Start(window, startWidth, startHeight))
	{
		if (eight && eight->missing)
		{
			NotRun("the game starts", sizeof(void*) == 8u ? "Windows has no Direct3D 8 for 64-bit programs" : "there is no Direct3D 8 device here");
			return gFailed;
		}
		if (nine && nine->missing)
		{
			NotRun("the game starts", "there is no Direct3D 9 device here");
			return gFailed;
		}
		if (gl && gl->missing)
		{
			NotRun("the game starts", "this OpenGL is too old");
			return gFailed;
		}
		Check("the game starts", false, api);
		return gFailed;
	}

	waits_checks::Waiter waiter;
	if (queues && !waiter.Open(game->Chain()))
	{
		Check("the game can wait for its swap chain", false);
		return gFailed;
	}

	// How fast the host is on WARP depends on the machine. So the game first goes on until frames come, then as slow as the host needs it
	int n = 0, x = 0;
	double period = scene || taa || unity || within ? 250.0 : 33.0; // both of a scene's sides are at work on the same processor
	double unsteady = 0.2;                // the pictures come up to this share of the period too early or too late
	const auto frame = [&](Seen* seen) {
		MSG m{};
		while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
		{
			if (look && m.message == WM_INPUT)
				look->Input(m.lParam);
			TranslateMessage(&m);
			DispatchMessageW(&m);
		}
		static double next = Now();
		static uint32_t random = 1u;
		random = random * 1664525u + 1013904223u;
		if (!twice || n % 2 == 0)
			x = (x + kStep) % static_cast<int>(game->width - kBar);
		waiter.Before();
		if (!game->Frame(x))
			return false;
		const double start = Now(), wait = period * (1.0 + unsteady * (static_cast<double>((random >> 16) % 15u) - 7.0) / 7.0);
		next = (std::max)(next + wait, start);
		if (next > start + 2.0 * period)
			next = start + wait;
		// Two looks at the display, half a period apart
		const double look = static_cast<double>((n * 37) % 50) / 100.0;
		++n;
		for (int i = 0; seen && i < 2; ++i)
		{
			const double at = start + (look + 0.5 * i) * 0.8 * period;
			WaitTill(at);
			Look(window, static_cast<int>(game->height), *seen);
		}
		WaitTill(next);
		return true;
	};
	const auto play = [&](int pictures, Seen* seen) {
		bool ok = true;
		for (int i = 0; ok && i < pictures; ++i)
			ok = frame(seen);
		return ok;
	};
	const auto until = [&](double ms, const auto& what) { // checked four times a second
		const double end = Now() + ms;
		for (double check = 0.0; Now() < end;)
		{
			if (!frame(nullptr))
				return false;
			if (Now() < check)
				continue;
			if (what())
				return true;
			check = Now() + 250.0;
		}
		return what();
	};
	// The host's test generator records the motion of every eighth picture four pictures later: the next one can still be of a picture before now,
	// where the motion wasn't found yet, the one after it can't
	const auto anew = [&] {
		for (int i = 0; i < 2; ++i)
		{
			while (!DeleteFileW(motion.c_str()) && GetLastError() == ERROR_SHARING_VIOLATION)
				Sleep(1);
			if (!until(60000.0, [&] { return !Text(motion).empty(); }))
				return false;
		}
		return true;
	};
	const auto shownFrames = [&] { return Record(record).size(); };
	// More than have to be shown: on a slow machine the host leaves out what the graphics card isn't through with in time, and has no frames between
	constexpr int kAfterResize = 12;
	PROCESS_INFORMATION other{}; // XeMFG-Host.exe, from outside
	const auto finish = [&] {
		if (laid)
		{
			Check("another mod's window over the game isn't taken for the game's", overlay.shown > 20u && Count(Text(log), "a window that the mouse goes through") == 1u,
				std::to_string(overlay.shown) + " pictures of its own");
			overlay.Stop();
		}
		if (twelve)
		{
			std::string message;
			const int errors = twelve->Errors(message);
			if (errors < 0)
				NotRun("Direct3D 12's debug layer has nothing to say", "it isn't installed");
			else
				Check("Direct3D 12's debug layer has nothing to say", errors == 0, errors ? std::to_string(errors) + ", the first: " + message : "");
		}
		waiter.Close();
		game.reset();
		if (cards)
		{
			const std::string host = Text(hostLog);
			const size_t way = host.find("a picture's way to the other graphics card");
			Check("the frames are made from pictures that went to another graphics card", Count(host, "the frames are made on another graphics card") == 1u && Count(host, "didn't get to the other") == 0u,
				way == std::string::npos ? "" : host.substr(way, host.find_first_of("\r\n", way) - way));
		}
		if (other.hProcess)
		{
			DestroyWindow(window);
			const bool ended = WaitForSingleObject(other.hProcess, 20000u) == WAIT_OBJECT_0;
			DWORD code = 1u;
			GetExitCodeProcess(other.hProcess, &code);
			Check("it ends with the game's window", ended && code == 0u, ended ? "exit code " + std::to_string(code) : "it goes on");
			if (!ended)
				TerminateProcess(other.hProcess, 1u);
		}
		const std::string said = Text(log); // the scene feed counts what failed
		std::string failed;
		std::istringstream lines(said);
		for (std::string line; std::getline(lines, line) && !lines.eof();) // the last line can still be on its way
			if (Count(line, "failed") != Count(line, "failed=0 "))
				failed += "\n  " + line;
		Check("nothing failed in the host", Count(Text(hostLog), "[error]") == 0u && failed.empty(), failed);
		std::printf("== %d failed\n", gFailed);
		std::fflush(stdout);
		DestroyWindow(window);
		return gFailed;
	};

	if (outside)
	{
		play(3, nullptr);
		SetForegroundWindow(window);
		if (GetForegroundWindow() != window)
		{
			NotRun("the frames come from outside the game", "the window can't have the focus here");
			return finish();
		}
		std::wstring line = L"\"" + folder + L"XeMFG-Host.exe\" --window " + std::to_wstring(HandleToULong(window));
		STARTUPINFOW si{};
		si.cb = sizeof(si);
		if (!CreateProcessW((folder + L"XeMFG-Host.exe").c_str(), line.data(), nullptr, nullptr, FALSE, 0, nullptr, folder.c_str(), &si, &other))
		{
			Check("XeMFG-Host.exe starts by itself", false, "error " + std::to_string(GetLastError()));
			return finish();
		}
		until(20000.0, [&] { return Count(Text(log), "the window's picture") + Count(Text(log), "Windows doesn't give") != 0u || WaitForSingleObject(other.hProcess, 0u) == WAIT_OBJECT_0; });
		if (Count(Text(log), "0x80070032") != 0u) // ERROR_NOT_SUPPORTED
		{
			NotRun("the frames come from outside the game", "this Windows has no Windows.Graphics.Capture");
			TerminateProcess(other.hProcess, 0u);
			return finish();
		}
		Check("Windows gives the window's picture", Count(Text(log), "the window's picture") == 1u);
		const std::string priority = Text(log);
		const size_t said = priority.find("the graphics card's priority: ");
		Check("a high priority on the graphics card is asked for once, whether it's given or not", Count(priority, "the graphics card's priority: ") == 1u,
			said == std::string::npos ? "" : priority.substr(said, priority.find('\n', said) - said));
	}
	const bool started = until(scene || taa || unity || within ? 120000.0 : 40000.0, [&] { return shownFrames() >= (scene || taa || unity || within ? 12u : 24u); });
	Check("the host shows its frames", started && Count(Text(log), "host: showing") >= 1u && Count(Text(hostLog), "host: showing") >= 1u, std::to_string(shownFrames()) + " frames, " +
		std::to_string(n) + " pictures");
	if (api == "d3d8full")
	{
		MONITORINFO screen{ sizeof(screen) };
		RECT r{};
		GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTOPRIMARY), &screen);
		GetWindowRect(window, &r);
		const size_t before = shownFrames();
		Check("a game that asks for the full screen gets a window that fills it, in the desktop's format", EqualRect(&r, &screen.rcMonitor) && Count(Text(log), "through system memory, 32 bits a pixel") >= 1u,
			std::to_string(r.right - r.left) + "x" + std::to_string(r.bottom - r.top));
		Check("its frames go on", started && play(24, nullptr) && shownFrames() > before + 12u, std::to_string(shownFrames() - before) + " frames for 24 pictures");
		return finish();
	}
	if (laid)
	{
		const size_t before = shownFrames();
		Check("its frames are the game's, and go on being that", started && play(24, nullptr) && shownFrames() > before + 12u && Count(Text(log) + Text(hostLog), "1280x800") == 0u &&
			Count(Text(log) + Text(hostLog), "320x200") >= 1u, std::to_string(shownFrames() - before) + " frames for 24 pictures");
		return finish();
	}
	if (queues)
	{
		const auto show = [&] { return game->Frame(x); };
		if (api != "d3d12waits")
		{
			// As long as the limit, with some too early and some too late
			const double limit = waits_checks::LimitMs(window, 2.0);
			if (limit == 0.0)
			{
				NotRun("a game that is held back may have one more picture on its way", "the display's rate isn't known here");
				return finish();
			}
			period = 1.03 * limit;
			std::printf("the limit is %.1f ms here\n", limit);
			if (waitsOff)
			{
				const bool goesOn = play(120, nullptr);
				const int free = waiter.Free(show);
				Check("switched off, the game keeps its own number", goesOn && Count(Text(log), waits_checks::kGiven) == 0u && free == 1 && waiter.Most() == 1u, std::to_string(free) + " are free");
				return finish();
			}
		}
		const auto slowly = [&](int pictures) { // the pause comes behind each, however long it takes itself
			for (int i = 0; i < pictures; ++i)
			{
				MSG m{};
				while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
					DispatchMessageW(&m);
				x = (x + kStep) % static_cast<int>(game->width - kBar);
				waiter.Before();
				if (!game->Frame(x))
					return false;
				WaitTill(Now() + 1.4 * period);
			}
			return true;
		};
		waits_checks::Run(window, waiter, [&] { return Text(log); }, until, [&](int pictures) { return play(pictures, nullptr); }, show, slowly, api != "d3d12waits");
		return finish();
	}
#ifdef VULKAN_GAME
	if (vulkanWaits)
	{
		const auto& driver = stand_in::It();
		const auto count = [&](const char* text) { return Count(Text(log), text); };
		const auto detail = [&] { return "picture " + std::to_string(driver.waitedFor) + " was waited for, the last one is " + std::to_string(driver.shown); };
		waits_checks::Changes changes;
		const bool given = changes.Settle(count, until) && play(4, nullptr);
		Check("a Vulkan game that is held back may have one more picture on its way", given && count("the game waits until its pictures are shown, each before the next one") == 1u &&
			driver.waitedFor + 2u == driver.shown && count(waits_checks::kGiven) == changes.gives, detail());
		if (waits_checks::Press(window, until))
		{
			const bool back = until(5000.0, [&] { return count(waits_checks::kBack) > changes.backs; }) && play(4, nullptr);
			Check("and waits for its last one again when it isn't held any more", back && driver.waitedFor + 1u == driver.shown && count(waits_checks::kBack) == changes.backs + 1u, detail());
		}
		else
			NotRun("and waits for its last one again when it isn't held any more", "the window can't have the focus here");
		std::string wrong;
		for (const std::string& w : driver.wrong)
			wrong += (wrong.empty() ? "" : "; ") + w;
		Check("Vulkan is used as it has to be", wrong.empty(), wrong);
		return finish();
	}
#endif
	if (api == "d3d12")
		Check("the log says how the game waits", Count(Text(log), "the game's swap chain: 3 buffers, the game doesn't wait for it") == 1u);
	if (api == "d3d12" && started && game->Queue())
	{
		const unsigned from = static_cast<unsigned>(shownFrames());
		Overlay::looks = true;
		const bool went = until(20000.0, [&] { return shownFrames() >= from + 8u; });
		Overlay::looks = false;
		std::scoped_lock guard(Overlay::lock);
		// Of the host's two in this process, the one that shows is the second one for compute. In 32 bits they are in another one
		Check("an overlay that comes later finds the game's queue and no other", went && Overlay::direct == std::set<ID3D12CommandQueue*>{ game->Queue() } &&
			Overlay::others.size() == (sizeof(void*) == 8u ? 2u : 0u), std::to_string(Overlay::direct.size()) + " direct ones, " + std::to_string(Overlay::others.size()) + " others");
	}
	const double median = HostsTime(Record(record));
	if (scene)
	{
		// The game's vectors are from one picture to the next, so the host has to get them all
		period = std::clamp(1.35 * median, 33.0, 2000.0);
		std::printf("a picture takes the host %.0f ms here, so the game shows one every %.0f ms\n", median, period);
		const char* const kind = camera ? "what moves by itself is searched for" : "motion is the game's";
		if (two) // what the generator gets is written by XeFG's stand-in alone
		{
			const bool found = until(120000.0, [&] { return Count(Text(hostLog), "compared with what Frayxel finds") >= 1u; });
			const size_t before = shownFrames();
			const bool goesOn = found && play(24, nullptr);
			const size_t more = shownFrames() - before;
			Check("Frayxel gets the game's motion vectors, and its frames go on", goesOn && more > 24u, std::to_string(more) + " frames");
			return finish();
		}
		SceneChecks(motion, [&] { return until(120000.0, [&] { return Count(Text(hostLog), kind) >= 1u; }) && anew(); }, [&](int pictures) { return play(pictures, nullptr); }, camera);
		if (!camera)
			Check("the log says how many pictures had the game's motion vectors", until(60000.0, [&] { return Count(Text(hostLog), "had the game's motion vectors and depth") >= 1u; }));
		if (api == "d3d12queues")
			Check("the game's motion vectors are checked by the pictures", Count(Text(hostLog), "compared with what is found in the pictures") >= 1u);
		if (api == "d3d12queues" || camera)
			return finish();
#ifdef VULKAN_GAME
		const auto says = [&] {
			const auto& driver = stand_in::It();
			std::string wrong;
			for (const std::string& w : driver.wrong)
				wrong += (wrong.empty() ? "" : "; ") + w;
			Check("Vulkan is used as it has to be", wrong.empty(), wrong);
			Check("the game's depth and motion are converted on its own queue", driver.computes == 3 && driver.dispatches >= 2 * 24, std::to_string(driver.dispatches) + " times");
		};
#endif
		// Another size: what crosses over is made again
		size_t before = shownFrames();
		SetWindowPos(window, HWND_TOPMOST, 40, 40, 720, 405, SWP_SHOWWINDOW);
		const bool resized = game->Resize(720u, 405u) && until(90000.0, [&] { return Count(Text(hostLog), "the game's depth and motion vectors, 720x405") == 1u; });
		Check("they are found again after a new size", resized && play(kAfterResize, nullptr) && shownFrames() > before + 8u, std::to_string(shownFrames() - before) + " frames");
#ifdef VULKAN_GAME
		if (vulkan)
		{
			// The picture before the interface, which this game draws in a pass of its own. First as if it were more of the scene
			Check("an interface is known by the order of the passes", PassesAreKnown());
			set(L"FindInterface", L"1");
			const bool plain = play(24, nullptr) && Count(Text(hostLog), "the picture without the interface") == 0u;
			Check("one that is drawn as if it were scene isn't taken for an interface", plain);
			ApartChecks(static_cast<SceneGameVk&>(*game).apart, motion, hostLog, until, [&](int pictures) { return play(pictures, nullptr); });
			set(L"FindInterface", L"0");
			says();
			return finish();
		}
#endif
		{
			auto* const eleven = dynamic_cast<SceneGame11*>(game.get());
			set(L"FindInterface", L"1");
			auto* const twelve = dynamic_cast<SceneGame12*>(game.get());
			ApartChecks(eleven ? eleven->apart : twelve->apart, motion, hostLog, until, [&](int pictures) { return play(pictures, nullptr); }, twelve ? &twelve->lists : nullptr);
			set(L"FindInterface", L"0");
		}
		// The game has no engine that would draw another size, so its picture is only gone over: DittoSR at the picture's own size
		setFeed(L"DlssMode", L"dlaa");
		set(L"SuperResolution", L"1");
		const bool found = until(120000.0, [&] { return Count(Text(log), "super resolution: DittoSR, 720x405 to 720x405") == 1u; });
		// A picture takes longer with it, on the same processor. So that is measured again, with one always waiting, and the game gives it that
		// time: one that comes too early is left out
		const double without = period;
		period = 33.0;
		before = shownFrames();
		const double began = Now();
		bool goesOn = found && play(16, nullptr);
		const double games = (Now() - began) / 16.0;
		std::vector<Shown> with = Record(record);
		with.erase(with.begin(), with.begin() + static_cast<ptrdiff_t>((std::min)(before, with.size())));
		// The host leaves out what the graphics card isn't through with a quarter of a second after the game showed it, and here that can be all of them.
		// Nothing is measured then, and the time from before super resolution was too short: the game's own time and the host's have to do
		const bool measured = std::count_if(with.begin(), with.end(), [](const Shown& w) { return w.frame == w.frames; }) >= 8;
		period = std::clamp(1.35 * (measured ? HostsTime(with) : median + games), without, 2000.0);
		const bool quick = period * (1.0 + unsteady) < 240.0; // what comes a quarter of a second after the last is a pause, and has no frames before it
		goesOn &= play(4, nullptr);
		before = shownFrames();
		goesOn = goesOn && play(12, nullptr);
		const size_t shown = shownFrames() - before;
		char detail[160];
		std::snprintf(detail, sizeof(detail), "%zu frames for 12 pictures, one every %.0f ms, before it %.0f ms", shown, period, without);
		Check("super resolution gets the game's picture, depth and motion", goesOn && shown >= (quick ? 18u : 10u), detail);
		if (!quick)
			NotRun("with frames between them", "a picture takes the host too long here");
		// From now on the game draws which way its surfaces face, and how rough they are, for the light before super resolution
		{
			auto* const eleven = dynamic_cast<SceneGame11*>(game.get());
			bool& draws = eleven ? eleven->surfaces : dynamic_cast<SceneGame12&>(*game).surfaces;
			draws = true;
			set(L"Ssr", L"1");
			const bool own = until(120000.0, [&] { return Count(Text(log), "the game's own normals agree with the depth: 0.9") == 1u; });
			std::istringstream lines(Text(log));
			std::string said;
			for (std::string line; std::getline(lines, line);)
				if (line.find("the game's own normals") != std::string::npos)
					said += "\n  " + line.substr(0u, 200u);
			Check("the game's own normals and roughness are found, and agree with the depth", own && Count(Text(log), "the game's own normals and roughness, 720x405") == 1u, own ? "" : said);
			set(L"Ssr", L"0");
			draws = false;
		}
		set(L"SuperResolution", L"0");
		return finish();
	}
#ifdef _M_X64
	if (unity)
	{
		auto& played = static_cast<BridgeGame&>(*game);
		period = std::clamp(1.35 * median, 33.0, 2000.0);
		std::printf("a picture takes the host %.0f ms here, so the game shows one every %.0f ms\n", median, period);
		BridgeChecks(played, motion, [&] { return until(120000.0, [&] { return Count(Text(hostLog), "motion is the game's") >= 1u; }) && anew(); }, [&](int pictures) { return play(pictures, nullptr); },
			[&](int pictures) {
				const double usual = std::exchange(period, (std::min)(period, 250.0)); // the host can leave pictures out, super resolution is the game's
				const bool all = play(pictures, nullptr);
				period = usual;
				return all;
			});
		const auto once = [&](const char* text) { return Count(Text(hostLog), text) == 1u; };
		Check("the picture without the interface crosses over once", once("the picture without the interface, 800x450 in format 28: for the generator"));
		size_t before = shownFrames();
		SetWindowPos(window, HWND_TOPMOST, 40, 40, 720, 405, SWP_SHOWWINDOW);
		const bool resized = game->Resize(720u, 405u) && until(90000.0, [&] { return once("the game's depth and motion vectors, 360x202") && once("interface, 720x405 in format 28: for the generator"); });
		Check("they are taken again after a new size", resized && play(kAfterResize, nullptr) && shownFrames() > before + 8u, std::to_string(shownFrames() - before) + " frames");
		// The bridge ends itself for the rest of the game when a call fails, so what is off counts at the next start
		set(L"SuperResolution", L"0");
		before = shownFrames();
		Check("switched off, it goes on until the game ends", play(12, nullptr) && shownFrames() > before + 6u && played.bridge.refused == 0u, std::to_string(played.bridge.refused) + " refused");
		return finish();
	}
	if (within)
	{
		auto& built = static_cast<BuiltGame&>(*game);
		period = std::clamp(1.35 * median, 33.0, 2000.0);
		std::printf("a picture takes the host %.0f ms here, so the game shows one every %.0f ms\n", median, period);
		BuiltChecks(built, motion, [&](const char* text) { return until(120000.0, [&] { return Count(Text(hostLog), text) + Count(Text(log), text) >= 1u; }); }, anew,
			[&](int pictures) { return play(pictures, nullptr); }, [&](bool on) { set(L"SuperResolution", on ? L"1" : L"0"); });
		return finish();
	}
#endif
	if (taa)
	{
		TaaChecks(*smoothed, log, told, until, [&](int pictures) { return play(pictures, nullptr); });
		const size_t before = shownFrames();
		const bool goesOn = play(24, nullptr) && shownFrames() > before + 12u;
		Check("the frames go on", goesOn, std::to_string(shownFrames() - before) + " frames");
		set(L"SuperResolution", L"0");
		setFeed(L"GameTaa", L"1");
		setFeed(L"KnownTaa", L"");
		return finish();
	}
	if (overlaid)
	{
		period = std::clamp(1.35 * median, 33.0, 2000.0);
		const bool found = until(120000.0, [&] { return Count(Text(hostLog), "the picture without the interface, 320x200") == 1u; });
		Check("the picture without the interface gets to the generator", found && Count(Text(log), "is found, before draw 2 over the scene") == 1u);
		// From here on the game is as far ahead of the host as the front lets it be: what is in a slot is written again as soon as the host has
		// given it back, so what the host still reads then comes from another picture. The generator tells of every eighth one
		const double usual = std::exchange(period, 1.0);
		constexpr int kTimes = 12;
		int times = 0, fewest = INT_MAX, of = 0, inside = 0, others = 0, wrong = 0;
		for (; times < kTimes; ++times)
		{
			DeleteFileW(motion.c_str());
			std::vector<std::array<int, 8>> places;
			if (!until(60000.0, [&] { return !(places = Colors(motion)).empty(); }))
				break;
			int here = 0, there = 0, off = 0;
			for (const auto& p : places) // x, y, the picture's color, the other one's
			{
				const int apart = (std::max)({ std::abs(p[2] - p[5]), std::abs(p[3] - p[6]), std::abs(p[4] - p[7]) });
				if (p[0] > Game9::kInterface[0] + 2 && p[0] < Game9::kInterface[2] - 2 && p[1] > Game9::kInterface[1] + 2 && p[1] < Game9::kInterface[3] - 2)
				{
					++here;
					there += apart > 60;
				}
				else if (p[0] < Game9::kInterface[0] - 2 || p[0] > Game9::kInterface[2] + 2 || p[1] < Game9::kInterface[1] - 2 || p[1] > Game9::kInterface[3] + 2)
					off += apart > 3;
			}
			inside = here;
			of = static_cast<int>(places.size());
			fewest = (std::min)(fewest, there);
			others = (std::max)(others, off);
			if (off != 0) // which of the two is late, and by how much: the bar along the topmost row of places, 20 pixels from one to the next
			{
				std::string bar[2];
				for (size_t p = 0; p < 16u; ++p)
					for (size_t t = 0; t < 2u; ++t)
						bar[t] += places[p][3u + t * 3u] > (kLight[1] + kDark[1]) / 2 ? '#' : '.';
				std::printf("  the picture      %s\n  the other of it  %s, %d places differ\n", bar[0].c_str(), bar[1].c_str(), off);
			}
			wrong += there != here || off != 0;
		}
		period = usual;
		Check("it is the picture but for the interface", times == kTimes && inside >= 12 && wrong == 0, std::to_string(wrong) + " of " + std::to_string(times) + " pictures wrong, at the worst " +
			std::to_string(times ? fewest : 0) + " of " + std::to_string(inside) + " places of the interface and " + std::to_string(others) + " others differ, of " + std::to_string(of));
		SetWindowPos(window, HWND_TOPMOST, 40, 40, 336, 200, SWP_SHOWWINDOW);
		const bool resized = game->Resize(336u, 200u) && until(120000.0, [&] { return Count(Text(hostLog), "the picture without the interface, 336x200") == 1u; });
		Check("and again after a new size", resized);
		set(L"FindInterface", L"0");
		return finish();
	}
	// The pacer and Frame Warp take a quarter of a second for a pause, and the front puts the surface away after half a second without a frame.
	// So where the host is slow the pictures come less unevenly: none that late, and still none before the host is through with the last
	const double each = twice ? 2.0 : 1.0; // of the game's for a picture that differs
	const double soonest = 1.08 * median / each, latest = 240.0 / each;
	period = (std::max)(33.0, 1.35 * median / each);
	bool fast = soonest * 11.0 <= latest * 9.0; // a tenth of the period at least
	if (look && 2.0 * period > 250.0)
	{
		// Frame Warp learns from sixteen pictures in a row, and one that comes a quarter of a second after the last, or is left out, is a pause. So the
		// host gets half as much time again as it needs, and hardly one is left out, but no more: at a picture every 230 ms this machine's delays
		// made every sixth one a pause, and it never saw sixteen in a row
		unsteady = 0.06;
		period = (std::max)(150.0, 1.5 * median / (1.0 - unsteady));
		fast = period <= 175.0;
	}
	else if (steady) // between two whole numbers of the frames that are shown
	{
		const double step = 1000.0 / kSteadyFps;
		fast = period <= 1.4 * step;
		period = 1.4 * step;
		unsteady = 0.06;
	}
	else if (fast && period * (1.0 + unsteady) > latest)
	{
		period = (soonest + latest) * 0.5;
		unsteady = (latest - soonest) / (latest + soonest);
	}
	const std::string slow = "a picture takes the host " + std::to_string(static_cast<int>(median)) + " ms here";
	std::printf("%s, so the game shows one every %.0f ms, %.0f %% more or less\n", slow.c_str(), period, unsteady * 100.0);
	if ((look || twice || steady) && !fast)
	{
		NotRun(look ? "how the view follows the mouse is found out" : twice ? "a picture that is shown twice counts once" : "frames come at a steady rate", slow);
		look = nullptr;
		return finish();
	}
	if (look)
	{
		// The game has the mouse for itself, as they do: the cursor can't leave the window and isn't seen
		RECT area{};
		GetWindowRect(window, &area);
		SetForegroundWindow(window);
		ClipCursor(&area);
		SetCursorPos((area.left + area.right) / 2, (area.top + area.bottom) / 2);
		while (ShowCursor(FALSE) >= 0) {}
		SetCursor(nullptr);
		// As quick as it can be for a frame to be turned all the way
		look->hand = std::make_unique<Hand>((std::min)(1.8, 0.1 / kLookPerCount / (kLookAge + median + period)));
		LookChecks(window, *look, hostLog, record, until, [&](int pictures) { return play(pictures, nullptr); });
		const std::string said = Text(hostLog);
		const size_t at = said.find("the graphics card takes the turn by itself");
		if (latches)
			Check("the graphics card takes a newer turn", at != std::string::npos, at == std::string::npos ? "the host doesn't say so" : said.substr(at, said.find_first_of("\r\n", at) - at));
		else
			Check("the graphics card has the turn from the list", at == std::string::npos);
		LatencyChecks(window, *look, hostLog, record, until);
		TestChecks(window, *look, folder, hostLog, until);
		ClipCursor(nullptr);
		look = nullptr;
		return finish();
	}

	const auto sees = [&](const char* name, const Seen& s) {
		if (!fast)
		{
			NotRun(name, slow);
			return;
		}
		const std::string detail = std::to_string(s.looks) + " looks: " + std::to_string(s.pictures) + " pictures, " + std::to_string(s.between) + " frames between, " +
			std::to_string(s.black) + " black, " + std::to_string(s.other) + " else";
		if (s.looks == 0 || s.black == s.looks)
			NotRun(name, "the screen can't be read here (" + detail + ")");
		else
			Check(name, s.between * 5 > s.looks && s.pictures * 5 > s.looks && (s.black + s.other) * 10 < s.looks, detail);
	};

	// How far the game gets while the graphics card is still at its last picture: only without LowLatency is it through with the next one
	const auto ahead = [&] {
		int went = 0, times = 0;
		for (; times < 12; ++times)
		{
			const int one = play(6, nullptr) ? plain->Ahead(x, 80u) : -1;
			if (one < 0)
				break;
			went += one;
		}
		const std::string detail = std::to_string(went) + " of " + std::to_string(times) + " times it was ahead";
		if (waits)
			Check("the game doesn't work ahead of the graphics card", times == 12 && went <= 1, detail);
		else
			Check("the game works ahead of the graphics card as long as it isn't to be kept from it", times == 12 && went >= 9, detail);
	};
	if (waits)
	{
		ahead();
		return finish();
	}

	Seen first{};
	play(8, nullptr);
	const size_t from = shownFrames();
	const int pictures = (std::max)(40, static_cast<int>(seconds * 1000.0 / period));
	Check("the game runs", play(pictures, &first));
	std::vector<Shown> all = Record(record);
	all.erase(all.begin(), all.begin() + static_cast<ptrdiff_t>((std::min)(from, all.size())));
	if (twice)
	{
		TwiceChecks(all, pictures);
		sees("the surface over the window has them", first);
	}
	else if (steady)
		SteadyChecks(all);
	if (slowly)
	{
		const auto between = std::count_if(all.begin(), all.end(), [](const Shown& s) { return s.frame < s.frames; });
		Check("a slow game is shown without frames between its pictures", between == 0 && static_cast<int>(all.size()) * 10 > pictures * 8, std::to_string(between) + " frames, " +
			std::to_string(all.size()) + " of " + std::to_string(pictures) + " pictures");
	}
	if (twice || steady || slowly)
		return finish();
	const auto generated = static_cast<int>(std::count_if(all.begin(), all.end(), [](const Shown& s) { return s.frame < s.frames; }));
	Check("nearly every picture has a generated frame before it", generated * 5 > pictures * 4, std::to_string(generated) + " of " + std::to_string(all.size()) + " frames, " +
		std::to_string(pictures) + " pictures");

	if (never || fails)
	{
		const std::string said = Text(hostLog);
		Check("Frayxel makes the frames where XeFG can't", Count(said, "XeFG makes the frames") == (fails ? 1u : 0u) && Count(said, "XeFG can't make the frames here, Frayxel does") == 1u &&
			Count(said, "host: off for this session") == 0u);
		if (never)
			Check("Frayxel makes the first and the last of three frames in one pass", Count(said, "Frayxel makes 3 frames in 2 passes") == 1u && generated * 5 > pictures * 12,
				std::to_string(generated) + " frames for " + std::to_string(pictures) + " pictures");
		return finish();
	}

	// Pacing: the frames' distances against the game's
	if (!fast)
		NotRun("frames are shown more evenly than the game's pictures", slow);
	else if (all.size() > 40u)
	{
		std::vector<double> shown, games, took;
		double late = 0.0, before = 0.0;
		for (size_t i = 1u; i < all.size(); ++i)
		{
			shown.push_back(all[i].shown - all[i - 1u].shown);
			late = (std::max)(late, all[i].shown - all[i].due);
			if (all[i].frame != all[i].frames)
				continue;
			took.push_back(all[i].ready - all[i].game);
			if (before != 0.0)
				games.push_back(all[i].game - before);
			before = all[i].game;
		}
		// The machine's cores are shared: where the host itself takes now less, now more time for a picture, it isn't the pacer that is measured
		double mean = 0.0, varies = 0.0, apart = 0.0;
		for (double t : took)
			mean += t / static_cast<double>(took.size());
		for (double t : took)
			varies += std::fabs(t - mean) / static_cast<double>(took.size());
		for (double g : games)
			apart += g / static_cast<double>(games.size());
		varies = varies / apart * 100.0;
		char detail[200];
		std::snprintf(detail, sizeof(detail), "%.1f %% against %.1f %% of the game's, at most %.1f ms late, the host's own time varies by %.1f %%", Uneven(shown), Uneven(games),
			late, varies);
		// The pacer's work, to go through it again with other numbers: since the last picture / until the first frame was ready / shown, in ms
		std::string trail;
		double lastGame = 0.0;
		for (size_t i = 0u; i < all.size() && trail.size() < 1800u; ++i)
		{
			if (all[i].frame != 1)
				continue;
			char step[64];
			std::snprintf(step, sizeof(step), " %.1f/%.1f/%.1f", lastGame != 0.0 ? all[i].game - lastGame : 0.0, all[i].ready - all[i].game, all[i].shown - all[i].game);
			lastGame = all[i].game;
			trail += step;
		}
		std::printf("pacing:%s\n", trail.c_str());
		if (Uneven(shown) >= Uneven(games) && varies > 0.5 * Uneven(games))
			NotRun("frames are shown more evenly than the game's pictures", detail);
		else
			Check("frames are shown more evenly than the game's pictures", Uneven(shown) < Uneven(games), detail);
	}
	else
		Check("frames are shown more evenly than the game's pictures", false, "too few frames");
	sees("the surface over the window has them", first);
	if (plain)
		ahead();
	until(1500.0, [] { return false; }); // the file is written once a second
	if (!outside) // the game's own calls aren't seen from there
		MeasureChecks(folder, Record(record));
	const auto at = [&] { // the window that the mouse would click on
		RECT area{};
		GetWindowRect(window, &area);
		return WindowFromPoint({ (area.left + area.right) / 2, (area.top + area.bottom) / 2 });
	};
	if (outside)
		Check("the mouse goes through to the game", at() == window);

	// Another size, of about as many pixels: the host needs as long for it, and the game goes on as quickly
	SetWindowPos(window, HWND_TOPMOST, 40, 40, 336, 200, SWP_SHOWWINDOW);
	size_t before = shownFrames();
	const bool resized = game->Resize(336u, 200u) && until(20000.0, [&] { return shownFrames() > before + 16u; });
	Seen second{};
	const bool goesOn = resized && play(16, &second) && Count(Text(hostLog), "picture 336x200") == 1u;
	Check("it goes on after a new size", goesOn, std::to_string(shownFrames() - before) + " frames");
	sees("the surface has the new size", second);

	// Fewer pixels than the window: FSR 1 fills it
	before = shownFrames();
	if (game->Stretches() && !outside) // the window's picture is as large as the window
	{
		SetWindowPos(window, HWND_TOPMOST, 40, 40, 400, 225, SWP_SHOWWINDOW);
		const bool smaller = game->Resize(320u, 200u) && until(20000.0, [&] { return shownFrames() > before + 16u; });
		Seen third{};
		const bool scaled = smaller && play(16, &third) && Count(Text(hostLog), "picture 320x200") == 2u;
		Check("a smaller picture is scaled up", scaled, std::to_string(shownFrames() - before) + " frames");
		if (third.looks && third.black < third.looks)
			Check("the scaled picture fills the window", third.black * 10 < third.looks, std::to_string(third.black) + " of " + std::to_string(third.looks) + " looks black");
		else
			NotRun("the scaled picture fills the window", "the screen can't be read here");
	}

	// The keys. A display that stands still for seconds holds the host up, which is the machine's doing
	const auto late = [&] { return Count(Text(hostLog), "the display is over"); };
	const size_t lateBefore = late();
	const auto key = [&](const char* name, bool ok, const std::string& detail) {
		if (!ok && late() > lateBefore)
			NotRun(name, "the display stood still for seconds here");
		else
			Check(name, ok, detail);
	};
	SetForegroundWindow(window);
	play(4, nullptr);
	if (GetForegroundWindow() == window)
	{
		const auto press = [&](WORD which, double ms = 200.0) {
			INPUT in{};
			in.type = INPUT_KEYBOARD;
			in.ki.wVk = which;
			SendInput(1, &in, sizeof(in));
			const double held = Now() + ms; // the host looks every 50 ms, or once a picture where one takes longer
			if (ms < 50.0)
				Sleep(static_cast<DWORD>(ms)); // the game's next picture would take longer than that
			else
				until(ms * 2.0, [&] { return Now() > held; });
			in.ki.dwFlags = KEYEVENTF_KEYUP;
			SendInput(1, &in, sizeof(in));
		};
		press(VK_END);
		const bool off = until(3000.0, [&] { return Count(Text(hostLog), "turned off") == 1u; }) && play(4 + static_cast<int>(1000.0 / period), nullptr);
		before = shownFrames();
		play(8, nullptr);
		const bool still = shownFrames() == before;
		press(VK_END);
		const bool on = off && still && until(10000.0, [&] { return shownFrames() > before + 8u; });
		key("the key turns it off and on", on, on ? "" : InFront(window));

		// A game that asks for the keys instead of waiting for them: before the menu, in it and after it
		held_checks::Asker asks(window);
		const auto holds = [&](double ms) {
			INPUT in{};
			in.type = INPUT_KEYBOARD;
			in.ki.wVk = 'K';
			in.ki.wScan = static_cast<WORD>(MapVirtualKeyW('K', MAPVK_VK_TO_VSC));
			SendInput(1, &in, sizeof(in));
			int down = 0;
			const double end = Now() + ms;
			for (int pictures = 0; pictures < 3 || Now() < end; ++pictures)
			{
				play(1, nullptr);
				down |= asks.Down();
			}
			in.ki.dwFlags = KEYEVENTF_KEYUP;
			SendInput(1, &in, sizeof(in));
			play(3, nullptr);
			return down;
		};
		const int askedBefore = outside ? 0 : holds(200.0);
		press(VK_INSERT);
		const bool opened = until(3000.0, [&] { return Count(Text(hostLog), "menu open") == 1u; }) && play(6, nullptr);
		const int askedOpen = outside || !opened ? 0 : holds(300.0);
		if (outside)
			Check("the menu has the mouse while it is open", at() != window);
		std::vector<DWORD> row;
		int panel = 0;
		if (Row(window, 200 / 2, row))
			for (const DWORD p : row)
				panel += !Near(p, kDark, 6) && !Near(p, kLight, 6);
		press(VK_INSERT);
		key("the menu opens and closes", opened && until(3000.0, [&] { return Count(Text(hostLog), "menu closed") == 1u; }), std::to_string(panel) + " of " +
			std::to_string(row.size()) + " pixels of a row aren't the game's, " + InFront(window));
		if (!outside && opened)
		{
			play(4, nullptr);
			const int askedAfter = holds(200.0);
			const std::string who = std::to_string(askedBefore) + " before, " + std::to_string(askedOpen) + " while it is open and " + std::to_string(askedAfter) + " after (1 GetAsyncKeyState, 2 GetKeyState, 4 GetKeyboardState, 8 DirectInput), " + InFront(window);
			if ((askedBefore & 1) == 0)
				NotRun("a game that asks for the keys gets none while the menu is open", who);
			else
				key("a game that asks for the keys gets none while the menu is open", askedOpen == 0 && (askedAfter & askedBefore) == askedBefore, who);
		}
		press(VK_INSERT, 5.0);
		const bool tapped = until(3000.0, [&] { return Count(Text(hostLog), "menu open") == 2u; });
		press(VK_INSERT, 5.0);
		key("a tap that is shorter than a picture counts too", tapped && until(3000.0, [&] { return Count(Text(hostLog), "menu closed") == 2u; }), InFront(window));
		if (opened && !outside)
			Check("the menu is in the language of the ini, and the font has its letters", Count(Text(hostLog), "the menu's language is vi") >= 1u && Count(Text(hostLog), "has all of its letters") >= 1u);
		if (outside)
			Check("the menu is there without the languages' files", Count(Text(hostLog), "the menu's language is") == 0u);
		if (outside)
			Check("the game has the mouse and the keyboard back", until(3000.0, [&] { return at() == window && GetForegroundWindow() == window; }));
	}
	else
	{
		NotRun("the key turns it off and on", "the window can't have the focus here");
		NotRun("the menu opens and closes", "the window can't have the focus here");
	}

	return finish();
}
