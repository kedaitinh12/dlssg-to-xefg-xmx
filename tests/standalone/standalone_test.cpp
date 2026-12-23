// SPDX-License-Identifier: GPL-3.0-or-later
//
// A small game without frame generation, with the standalone in it: a bar moves over a dark picture, at uneven frame times. WARP does the
// drawing, the host's test generator the frames (XEMFG_STANDALONE_TEST=1), so no GPU and no libxess_fg.dll is needed. What it proves is the
// way there and back: hooks, shared textures, the host in the game or in its own process, the pacer, the surface over the window, the menu.
//
// Windows' own WARP can crash in its shader compiler on the optical flow (OptiScaler-F5's nr_flow_motion_fill_gpu.cpp saw it too), so a
// newer one is used when there is one: warp\x64 and warp\win32 beside this, from the NuGet package Microsoft.Direct3D.WARP.
//
//   standalone_test64.exe <d3d11|d3d12> [seconds]      next to the standalone's files
//
// Each check says passed, failed or not run. The exit code is the number of failed ones.

#include <Windows.h>
#include <d3d11_1.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <DbgHelp.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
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
	}
	std::fflush(stdout);
	return EXCEPTION_EXECUTE_HANDLER;
}

constexpr int kBar = 48, kStep = 12; // the bar's width and its step from picture to picture
constexpr BYTE kDark[3] = { 16, 32, 64 }, kLight[3] = { 240, 224, 192 };

class Game
{
public:
	virtual ~Game() = default;
	virtual bool Start(HWND window, UINT w, UINT h) = 0;
	virtual bool Frame(int x) = 0; // draws and shows one picture with the bar at x
	virtual bool Resize(UINT w, UINT h) = 0;
	UINT width = 0u, height = 0u;
};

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
		return SUCCEEDED(chain->Present(0, 0));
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

class Game12 final : public Game
{
public:
	~Game12() override { Wait(done); }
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
		const auto d = ChainDesc(w, h);
		ComPtr<IDXGISwapChain1> c;
		return SUCCEEDED(factory->CreateSwapChainForHwnd(queue.Get(), window, &d, nullptr, nullptr, &c)) && SUCCEEDED(c.As(&chain)) && Targets();
	}
	bool Frame(int x) override
	{
		const UINT i = chain->GetCurrentBackBufferIndex();
		if (!Wait(used[i]))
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
		const HRESULT hr = chain->Present(0, 0);
		queue->Signal(fence.Get(), ++done); // behind the present, which uses the buffer too
		used[i] = done;
		return SUCCEEDED(hr);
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
	// The debug layer sees what the standalone does with the game's queue and buffers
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
	ComPtr<ID3D12InfoQueue> messages;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12DescriptorHeap> heap;
	ComPtr<ID3D12CommandAllocator> allocators[3];
	ComPtr<ID3D12GraphicsCommandList> list;
	ComPtr<ID3D12Fence> fence;
	ComPtr<ID3D12Resource> buffers[3];
	ComPtr<IDXGISwapChain3> chain;
	UINT64 done = 0u, used[3]{};
};

double Now()
{
	LARGE_INTEGER t{}, f{};
	QueryPerformanceCounter(&t);
	QueryPerformanceFrequency(&f);
	return static_cast<double>(t.QuadPart) * 1000.0 / static_cast<double>(f.QuadPart);
}

std::wstring Folder()
{
	wchar_t path[MAX_PATH]{};
	GetModuleFileNameW(nullptr, path, MAX_PATH);
	std::wstring f(path);
	f.resize(f.find_last_of(L'\\') + 1u);
	return f;
}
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

struct Shown
{
	int picture, frame, frames;
	double game, ready, due, shown;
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
		if (sscanf_s(line.c_str(), "%d,%d,%d,%lf,%lf,%lf,%lf", &s.picture, &s.frame, &s.frames, &s.game, &s.ready, &s.due, &s.shown) == 7)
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

} // namespace

int main(int argc, char** argv)
{
	SetUnhandledExceptionFilter(&Crash);
	const std::string api = argc > 1 ? argv[1] : "d3d11";
	const double seconds = argc > 2 ? std::atof(argv[2]) : 6.0;
	const std::wstring folder = Folder(), record = folder + L"record.csv", log = folder + L"XeMFG-Standalone.log", hostLog = folder + L"host.log";
	for (const auto& f : { record, log, hostLog })
		DeleteFileW(f.c_str());
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_TEST", L"1");
	SetEnvironmentVariableW(L"XEMFG_STANDALONE_RECORD", record.c_str());
	std::printf("== %s, %d-bit\n", api.c_str(), static_cast<int>(sizeof(void*) * 8u));
	std::printf("WARP: %s\n", LoadLibraryW((folder + (sizeof(void*) == 8u ? L"warp\\x64\\d3d10warp.dll" : L"warp\\win32\\d3d10warp.dll")).c_str()) ? "the package's" : "Windows' own");

	// For the host in this process, before anything makes a device
	ComPtr<ID3D12Debug> debug;
	if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug))))
		debug->EnableDebugLayer();

	const HMODULE front = LoadLibraryW((folder + (sizeof(void*) == 8u ? L"XeMFG-Standalone64.asi" : L"XeMFG-Standalone32.asi")).c_str());
	const auto ready = front ? reinterpret_cast<int (*)()>(GetProcAddress(front, "XeMFG_StandaloneReady")) : nullptr;
	Check("the front loads and hooks", ready && ready() == 1, ready ? "" : "error " + std::to_string(GetLastError()));
	if (!ready)
		return 1;

	WNDCLASSW wc{};
	wc.lpfnWndProc = DefWindowProcW;
	wc.hInstance = GetModuleHandleW(nullptr);
	wc.lpszClassName = L"StandaloneTest";
	RegisterClassW(&wc);
	SetProcessDPIAware();
	const HWND window = CreateWindowExW(WS_EX_TOPMOST, wc.lpszClassName, L"standalone_test", WS_POPUP | WS_VISIBLE, 40, 40, 480, 270, nullptr, nullptr, wc.hInstance, nullptr);
	SetForegroundWindow(window);
	std::unique_ptr<Game> game;
	Game12* twelve = nullptr;
	if (api == "d3d12")
	{
		auto g = std::make_unique<Game12>();
		twelve = g.get();
		game = std::move(g);
	}
	else if (api == "d3d11")
		game = std::make_unique<Game11>();
	if (!game || !window || !game->Start(window, 480u, 270u))
	{
		Check("the game starts", false, api);
		return gFailed;
	}

	// How fast the host is on WARP depends on the machine. So the game first goes on until frames come, then as slow as the host needs it
	int n = 0, x = 0;
	double period = 33.0;
	const auto frame = [&](Seen* seen) {
		MSG m{};
		while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
		{
			TranslateMessage(&m);
			DispatchMessageW(&m);
		}
		static double next = Now();
		x = (x + kStep) % static_cast<int>(game->width - kBar);
		if (!game->Frame(x))
			return false;
		// The pictures come up to a fifth of the period too early or too late
		const double start = Now(), wait = period * (1.0 + 0.2 * (static_cast<double>((n * 7919) % 15) - 7.0) / 7.0);
		next = (std::max)(next + wait, start);
		if (next > start + 2.0 * period)
			next = start + wait;
		// Two looks at the display, half a period apart
		const double look = static_cast<double>((n * 37) % 50) / 100.0;
		++n;
		for (int i = 0; seen && i < 2; ++i)
		{
			const double at = start + (look + 0.5 * i) * 0.8 * period;
			while (Now() < at)
				Sleep(1);
			Look(window, static_cast<int>(game->height), *seen);
		}
		while (Now() < next)
			Sleep(1);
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
	const auto shownFrames = [&] { return Record(record).size(); };

	const bool started = until(40000.0, [&] { return shownFrames() >= 24u; });
	Check("the host shows its frames", started && Count(Text(log), "host: showing") >= 1u && Count(Text(hostLog), "host: showing") >= 1u, std::to_string(shownFrames()) + " frames, " +
		std::to_string(n) + " pictures");
	std::vector<Shown> all = Record(record);
	std::vector<double> cost;
	for (size_t i = all.size() / 2u; i < all.size(); ++i)
		cost.push_back(all[i].ready - all[i].game);
	std::sort(cost.begin(), cost.end());
	if (!cost.empty())
		period = (std::max)(33.0, 1.6 * cost[cost.size() / 2u]);
	std::printf("a picture takes the host %.0f ms here, so the game shows one every %.0f ms\n", cost.empty() ? 0.0 : cost[cost.size() / 2u], period);

	const auto sees = [](const char* name, const Seen& s) {
		const std::string detail = std::to_string(s.looks) + " looks: " + std::to_string(s.pictures) + " pictures, " + std::to_string(s.between) + " frames between, " +
			std::to_string(s.black) + " black, " + std::to_string(s.other) + " else";
		if (s.looks == 0 || s.black == s.looks)
			NotRun(name, "the screen can't be read here (" + detail + ")");
		else
			Check(name, s.between * 5 > s.looks && s.pictures * 5 > s.looks && (s.black + s.other) * 10 < s.looks, detail);
	};

	Seen first{};
	play(8, nullptr);
	const size_t from = shownFrames();
	const int pictures = (std::max)(40, static_cast<int>(seconds * 1000.0 / period));
	Check("the game runs", play(pictures, &first));
	all = Record(record);
	all.erase(all.begin(), all.begin() + static_cast<ptrdiff_t>((std::min)(from, all.size())));
	const auto generated = static_cast<int>(std::count_if(all.begin(), all.end(), [](const Shown& s) { return s.frame < s.frames; }));
	Check("nearly every picture has a generated frame before it", generated * 5 > pictures * 4, std::to_string(generated) + " of " + std::to_string(all.size()) + " frames, " +
		std::to_string(pictures) + " pictures");

	// Pacing: the frames' distances against the game's
	if (all.size() > 40u)
	{
		const auto uneven = [](const std::vector<double>& v) {
			double mean = 0.0, off = 0.0;
			for (double d : v)
				mean += d;
			mean /= static_cast<double>(v.size());
			for (double d : v)
				off += std::fabs(d - mean);
			return off / static_cast<double>(v.size()) / mean * 100.0;
		};
		std::vector<double> shown, games;
		double late = 0.0, before = 0.0;
		for (size_t i = 1u; i < all.size(); ++i)
		{
			shown.push_back(all[i].shown - all[i - 1u].shown);
			late = (std::max)(late, all[i].shown - all[i].due);
			if (all[i].frame != all[i].frames)
				continue;
			if (before != 0.0)
				games.push_back(all[i].game - before);
			before = all[i].game;
		}
		char detail[160];
		std::snprintf(detail, sizeof(detail), "%.1f %% against %.1f %% of the game's, at most %.1f ms late", uneven(shown), uneven(games), late);
		Check("frames are shown more evenly than the game's pictures", uneven(shown) < uneven(games), detail);
	}
	else
		Check("frames are shown more evenly than the game's pictures", false, "too few frames");
	sees("the surface over the window has them", first);

	// Another size
	SetWindowPos(window, HWND_TOPMOST, 40, 40, 640, 360, SWP_SHOWWINDOW);
	size_t before = shownFrames();
	const bool resized = game->Resize(640u, 360u) && until(20000.0, [&] { return shownFrames() > before + 16u; });
	Seen second{};
	Check("it goes on after a new size", resized && play(16, &second) && Count(Text(hostLog), "picture 640x360") == 1u, std::to_string(shownFrames() - before) + " frames");
	sees("the surface has the new size", second);

	// Fewer pixels than the window: FSR 1 fills it
	before = shownFrames();
	const bool smaller = game->Resize(400u, 225u) && until(20000.0, [&] { return shownFrames() > before + 16u; });
	Seen third{};
	Check("a smaller picture is scaled up", smaller && play(16, &third) && Count(Text(hostLog), "picture 400x225") == 1u, std::to_string(shownFrames() - before) + " frames");
	if (third.looks && third.black < third.looks)
		Check("the scaled picture fills the window", third.black * 10 < third.looks, std::to_string(third.black) + " of " + std::to_string(third.looks) + " looks black");
	else
		NotRun("the scaled picture fills the window", "the screen can't be read here");

	// The keys
	SetForegroundWindow(window);
	play(4, nullptr);
	if (GetForegroundWindow() == window)
	{
		const auto press = [&](WORD key) {
			INPUT in{};
			in.type = INPUT_KEYBOARD;
			in.ki.wVk = key;
			SendInput(1, &in, sizeof(in));
			const double held = Now() + 200.0; // the host looks every 50 ms at the latest
			until(400.0, [&] { return Now() > held; });
			in.ki.dwFlags = KEYEVENTF_KEYUP;
			SendInput(1, &in, sizeof(in));
		};
		press(VK_END);
		const bool off = until(3000.0, [&] { return Count(Text(hostLog), "turned off") == 1u; }) && play(4 + static_cast<int>(1000.0 / period), nullptr);
		before = shownFrames();
		play(8, nullptr);
		const bool still = shownFrames() == before;
		press(VK_END);
		Check("the key turns it off and on", off && still && until(10000.0, [&] { return shownFrames() > before + 8u; }));

		press(VK_INSERT);
		const bool opened = until(3000.0, [&] { return Count(Text(hostLog), "menu open") == 1u; }) && play(6, nullptr);
		std::vector<DWORD> row;
		int panel = 0;
		if (Row(window, 360 / 2, row))
			for (const DWORD p : row)
				panel += !Near(p, kDark, 6) && !Near(p, kLight, 6);
		press(VK_INSERT);
		Check("the menu opens and closes", opened && until(3000.0, [&] { return Count(Text(hostLog), "menu closed") == 1u; }), std::to_string(panel) + " of " +
			std::to_string(row.size()) + " pixels of a row aren't the game's");
	}
	else
	{
		NotRun("the key turns it off and on", "the window can't have the focus here");
		NotRun("the menu opens and closes", "the window can't have the focus here");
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
	Check("nothing failed in the host", Count(Text(hostLog), "[error]") == 0u && Count(Text(log), "failed") == 0u);
	std::printf("== %d failed\n", gFailed);
	std::fflush(stdout);
	game.reset();
	DestroyWindow(window);
	return gFailed;
}
