// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone host: takes the game's pictures out of the shared slots, estimates the motion between them, has the frames between
// made, and shows all of them at the times the pacer gives. See Protocol.h.
//
// Two queues and two threads. The worker records everything that makes frames on a compute queue. The other thread owns the surface: it
// waits on the CPU for a frame to be done, until its time has come, then copies and presents it on a direct queue of its own. No queue ever
// waits for another one on the GPU, and never for the game's.

#include "Host.h"

#include "Generator.h"
#include "HostSettings.h"
#include "Menu.h"
#include "PacerPolicy.h"
#include "PluginBridge.h"
#include "../../third_party/optical_f5low/OpticalFlow_Dx12.h"

#include <d3d12.h>
#include <dcomp.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <share.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "XemfgTake.h"
#include "XemfgMotion.h"
#include "XemfgSceneMotion.h"
#include "XemfgShowVs.h"
#include "XemfgShowPs.h"
#include "XemfgShowEasuPs.h"
#include "XemfgShowRcasPs.h"
#include "XemfgShowMakoPs.h"

using Microsoft::WRL::ComPtr;

namespace xemfg_standalone
{
namespace
{
constexpr uint32_t kGroups = 2u;      // one is shown while the next is made
constexpr uint32_t kBackBuffers = 3u;
constexpr DWORD kGpuTimeoutMs = 2000u;
constexpr auto kRead = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto kWrite = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr auto kCommon = D3D12_RESOURCE_STATE_COMMON;

int64_t Now() noexcept
{
	LARGE_INTEGER t{};
	QueryPerformanceCounter(&t);
	return t.QuadPart;
}

int64_t TicksPerSecond() noexcept
{
	static const int64_t f = [] { LARGE_INTEGER v{}; QueryPerformanceFrequency(&v); return v.QuadPart; }();
	return f;
}

// The picture as the host works on it: 8 bits, 10 bits or half floats. UNKNOWN for a format that isn't taken
DXGI_FORMAT WorkFormat(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
	case DXGI_FORMAT_R8G8B8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
	case DXGI_FORMAT_B8G8R8X8_UNORM:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
		return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R10G10B10A2_TYPELESS:
		return DXGI_FORMAT_R10G10B10A2_UNORM;
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		return DXGI_FORMAT_R16G16B16A16_FLOAT;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// What a slot is read as: the picture's values as they are, without an sRGB conversion
DXGI_FORMAT ReadFormat(DXGI_FORMAT f) noexcept
{
	switch (f)
	{
	case DXGI_FORMAT_B8G8R8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8A8_TYPELESS:
		return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_B8G8R8X8_UNORM:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
		return DXGI_FORMAT_B8G8R8X8_UNORM;
	default:
		return WorkFormat(f);
	}
}

HostSettings ReadSettings(const wchar_t* ini) noexcept
{
	HostSettings s{};
	if (!ini || !*ini)
		return s;
	const auto number = [ini](const wchar_t* key, int fallback) noexcept {
		return static_cast<int>(GetPrivateProfileIntW(L"Standalone", key, fallback, ini));
	};
	s.multiplier = static_cast<uint32_t>((std::max)(number(L"Multiplier", static_cast<int>(s.multiplier)), 0));
	s.limitToDisplay = number(L"LimitToDisplay", s.limitToDisplay) != 0;
	s.upscale = number(L"Upscale", s.upscale) != 0;
	s.scaler = static_cast<Scaler>((std::max)(number(L"Scaler", 0), 0));
	s.sharpness = number(L"Sharpness", s.sharpness);
	s.vsync = number(L"VSync", s.vsync) != 0;
	s.sceneData = number(L"SceneData", s.sceneData) != 0;
	s.toggleKey = static_cast<uint32_t>((std::max)(number(L"ToggleKey", static_cast<int>(s.toggleKey)), 0));
	s.menuKey = static_cast<uint32_t>((std::max)(number(L"MenuKey", static_cast<int>(s.menuKey)), 0));
	return Clamped(s);
}

// What the menu changes. off: with generated frames off, which is a multiplier of 1 in the file
bool WriteSettings(const wchar_t* ini, const HostSettings& s, bool off) noexcept
{
	if (!ini || !*ini)
		return false;
	const auto number = [ini](const wchar_t* key, int value) noexcept {
		wchar_t text[16]{};
		_itow_s(value, text, 10);
		return WritePrivateProfileStringW(L"Standalone", key, text, ini) != FALSE;
	};
	return number(L"Multiplier", off ? 1 : static_cast<int>(s.multiplier)) && number(L"LimitToDisplay", s.limitToDisplay) &&
		number(L"Upscale", s.upscale) && number(L"Scaler", static_cast<int>(s.scaler)) && number(L"Sharpness", s.sharpness) && number(L"VSync", s.vsync) &&
		number(L"SceneData", s.sceneData);
}

double RefreshRate(HWND window) noexcept
{
	MONITORINFOEXW info{};
	info.cbSize = sizeof(info);
	DEVMODEW mode{};
	mode.dmSize = sizeof(mode);
	if (!GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &info) ||
		!EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode) || mode.dmDisplayFrequency <= 1u)
		return 0.0;
	return static_cast<double>(mode.dmDisplayFrequency);
}

// Sleeps to just before a time and spins the rest
class Clock
{
public:
	Clock() noexcept
	{
		timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
		if (!timer)
		{
			timer = CreateWaitableTimerExW(nullptr, nullptr, 0, TIMER_ALL_ACCESS);
			coarse = true;
		}
	}
	~Clock()
	{
		if (timer)
			CloseHandle(timer);
	}
	void Until(int64_t at) noexcept
	{
		const int64_t spin = TicksPerSecond() / (coarse ? 500 : 1250); // 2 ms, or 0.8 ms with the fine timer
		const int64_t left = at - Now() - spin;
		if (left > 0 && timer)
		{
			LARGE_INTEGER due{};
			due.QuadPart = -static_cast<LONGLONG>(static_cast<double>(left) * 1e7 / static_cast<double>(TicksPerSecond()));
			if (due.QuadPart < 0 && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE))
				WaitForSingleObject(timer, 1000);
		}
		while (Now() < at)
			YieldProcessor();
	}

private:
	HANDLE timer = nullptr;
	bool coarse = false;
};

D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) noexcept
{
	D3D12_RESOURCE_BARRIER b{};
	b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
	b.Transition.pResource = r;
	b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
	b.Transition.StateBefore = from;
	b.Transition.StateAfter = to;
	return b;
}

class Host
{
public:
	Host(const HostStart& s, HostLogFn l) noexcept : start(s), block(*s.block), log(l) {}
	~Host() { Stop(); }

	bool Run() noexcept
	{
		settings = ReadSettings(start.ini);
		block.hostPid = GetCurrentProcessId();
		on = settings.multiplier != 1u;
		if (!on)
			settings.multiplier = 2u; // what the key turns on
		saved = settings;
		savedOn = on;
		working = on;
		Say("info", "host: %ux%s, limit to display %d, upscale %d (scaler %u, sharpness %d), keys 0x%02X and 0x%02X (menu)", on ? settings.multiplier : 1u,
			settings.multiplier == 0u ? " (automatic)" : "", settings.limitToDisplay, settings.upscale, static_cast<unsigned>(settings.scaler), settings.sharpness,
			settings.toggleKey, settings.menuKey);
		SetState(working ? HostState::Starting : HostState::Passing);
		Follow();

		bool ok = true;
		while (!Stopping())
		{
			HANDLE handles[2] = { start.wake, start.game };
			const DWORD woke = WaitForMultipleObjects(start.game ? 2u : 1u, handles, FALSE, 50u);
			if (woke == WAIT_OBJECT_0 + 1u)
				break; // the game is gone
			if (failed)
				continue; // the front shows the game's own frames from here on
			Messages();
			Keys();
			Follow();
			const uint32_t wanted = block.request.generation.load(std::memory_order_acquire);
			if (wanted != 0u && wanted != generation && !Rebuild(wanted))
			{
				ok = false;
				continue;
			}
			if (!working || generation == 0u)
				continue;
			const uint64_t newest = block.picture.load(std::memory_order_acquire);
			if (newest == last)
				continue;
			if (last != 0u && newest > last + 1u)
				block.skipped.fetch_add(newest - last - 1u, std::memory_order_relaxed);
			Take(newest);
			last = newest;
		}
		Stop();
		return ok;
	}

private:
	struct Group
	{
		ComPtr<ID3D12Resource> picture;
		ComPtr<ID3D12Resource> made[kMaxMultiplier - 1u];
		ComPtr<ID3D12CommandAllocator> allocators[kMaxMultiplier];
		uint64_t done[kMaxMultiplier]{}; // of the work fence, for each frame in the order they're shown
		uint32_t frames = 0u;            // the picture is the last of them
		uint32_t timed = 0u;             // the multiplier it was made with, once the graphics card's time for it can be read. 0: not timed
		int64_t at = 0;
		uint64_t number = 0u;
		bool busy = false; // waiting to be shown, or being shown
	};

	bool Stopping() const noexcept { return block.stop.load(std::memory_order_acquire) != 0u; }

	void Say(const char* level, const char* format, ...) noexcept
	{
		if (!log)
			return;
		char text[512];
		va_list args;
		va_start(args, format);
		std::vsnprintf(text, sizeof(text), format, args);
		va_end(args);
		log(level, text);
	}

	void SetState(HostState s) noexcept { block.state.store(static_cast<uint32_t>(s), std::memory_order_release); }

	bool Fail(Reason r, HRESULT hr, const char* where) noexcept
	{
		if (failed)
			return false;
		failed = true;
		block.reason.store(static_cast<uint32_t>(r), std::memory_order_release);
		SetState(HostState::Failed);
		Say("error", "host: off for this session: %s at %s (0x%08x). The game shows its own frames", ReasonName(r), where, static_cast<unsigned>(hr));
		return false;
	}

	// What the debug layer has against this file, when it is on
	void Messages() noexcept
	{
		for (; messages && message < messages->GetNumStoredMessages(); ++message)
		{
			SIZE_T bytes = 0;
			messages->GetMessage(message, nullptr, &bytes);
			std::vector<char> data(bytes);
			auto* m = reinterpret_cast<D3D12_MESSAGE*>(data.data());
			if (bytes != 0 && SUCCEEDED(messages->GetMessage(message, m, &bytes)) && m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
				Say("error", "debug layer: %s", m->pDescription);
		}
	}

	HostSettings Settings() const noexcept
	{
		std::scoped_lock guard(settingsMutex);
		return settings;
	}

	bool Pressed(uint32_t key, bool& wasDown) const noexcept
	{
		if (key == 0u)
			return false;
		const bool down = (GetAsyncKeyState(static_cast<int>(key)) & 0x8000) != 0;
		const bool pressed = down && !wasDown;
		wasDown = down;
		if (!pressed)
			return false;
		const HWND front = GetForegroundWindow(); // not what is typed into another window
		return front == nullptr || GetAncestor(front, GA_ROOT) == GetAncestor(Window(), GA_ROOT);
	}

	void Keys() noexcept
	{
		const HostSettings s = Settings();
		if (Pressed(s.toggleKey, toggleDown))
			on = !on;
		if (!Pressed(s.menuKey, menuDown))
			return;
		const bool open = !menuOpen;
		menuOpen = open;
		block.menuOpen.store(open ? 1u : 0u, std::memory_order_release);
		Say("info", "host: menu %s", open ? "open" : "closed");
		if (open)
			return;
		SavePluginSettings();
		if (std::memcmp(&s, &saved, sizeof(s)) == 0 && savedOn == on)
			return;
		saved = s;
		savedOn = on;
		if (!WriteSettings(start.ini, s, !on))
			Say("warn", "host: XeMFG-Standalone.ini couldn't be written");
	}

	// What the keys and the menu ask for. The menu is drawn over the frames, so they're shown while it is open, generated or not
	void Follow() noexcept
	{
		const uint32_t asked = Settings().multiplier, wanted = !on ? 1u : asked == 0u ? automatic.Current() : asked;
		if (wanted != multiplier)
		{
			if (multiplier != 0u)
				Say("info", "host: %ux%s", wanted, on && asked == 0u ? " (automatic)" : "");
			multiplier = wanted;
			block.multiplier.store(wanted, std::memory_order_release);
			limitStale = restart = true; // the generator hasn't seen the last pictures, or makes another number of frames
		}
		const bool work = on || menuOpen;
		if (work == working)
			return;
		working = work;
		restart = true;
		SetState(work ? HostState::Starting : HostState::Passing);
		Say("info", "host: turned %s", work ? "on" : "off");
	}

	HWND Window() const noexcept { return reinterpret_cast<HWND>(static_cast<uintptr_t>(block.request.window)); }

	// ---- What lives as long as the host ------------------------------------------------------------------------------------------

	bool EnsureDevice() noexcept
	{
		if (device)
			return true;
		ComPtr<IDXGIFactory4> factory;
		HRESULT hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&factory));
		if (FAILED(hr))
			return Fail(Reason::NoAdapter, hr, "CreateDXGIFactory2");
		// By name. d3d12.lib has these two by ordinal, which isn't the same function in every d3d12.dll a game may have beside it
		const HMODULE d3d12 = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		const auto createDevice = d3d12 ? reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(GetProcAddress(d3d12, "D3D12CreateDevice")) : nullptr;
		const auto debugInterface = d3d12 ? reinterpret_cast<PFN_D3D12_GET_DEBUG_INTERFACE>(GetProcAddress(d3d12, "D3D12GetDebugInterface")) : nullptr;
		if (!createDevice)
			return Fail(Reason::NoDevice, E_NOINTERFACE, "d3d12.dll");
		wchar_t text[8]{};
		const bool test = GetEnvironmentVariableW(L"XEMFG_STANDALONE_TEST", text, 8u) == 1u && text[0] == L'1';
		if (test && start.game && debugInterface) // in the game's process the test's game has done it
		{
			ComPtr<ID3D12Debug> debug;
			if (SUCCEEDED(debugInterface(IID_PPV_ARGS(&debug))))
				debug->EnableDebugLayer();
		}
		LUID luid{ block.request.luidLow, block.request.luidHigh };
		ComPtr<IDXGIAdapter1> adapter;
		hr = factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter));
		if (FAILED(hr))
			return Fail(Reason::NoAdapter, hr, "EnumAdapterByLuid");
		hr = createDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
		if (FAILED(hr))
			return Fail(Reason::NoDevice, hr, "D3D12CreateDevice");
		DXGI_ADAPTER_DESC1 ad{};
		adapter->GetDesc1(&ad);
		dxgi = factory;
		if (SUCCEEDED(device.As(&messages))) // only with the debug layer
			Say("info", "host: Direct3D 12's debug layer is on");

		D3D12_COMMAND_QUEUE_DESC q{};
		q.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
		q.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
		if (FAILED(hr = device->CreateCommandQueue(&q, IID_PPV_ARGS(&workQueue))))
			return Fail(Reason::NoDevice, hr, "the compute queue");
		q.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
		if (FAILED(hr = device->CreateCommandQueue(&q, IID_PPV_ARGS(&showQueue))))
			return Fail(Reason::NoDevice, hr, "the direct queue");
		workQueue->SetName(L"XeMFG standalone, frames");
		showQueue->SetName(L"XeMFG standalone, showing");
		if (FAILED(hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&workFence))) ||
			FAILED(hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&showFence))))
			return Fail(Reason::NoDevice, hr, "the fences");
		workEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		slotEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		showEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		frameEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (!workEvent || !slotEvent || !showEvent || !frameEvent)
			return Fail(Reason::NoDevice, HRESULT_FROM_WIN32(GetLastError()), "the events");

		for (auto& g : groups)
			for (auto& a : g.allocators)
				if (FAILED(hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&a))))
					return Fail(Reason::NoDevice, hr, "the allocators");
		for (auto& a : showAllocators)
			if (FAILED(hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a))))
				return Fail(Reason::NoDevice, hr, "the allocators");
		if (FAILED(hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, groups[0].allocators[0].Get(), nullptr, IID_PPV_ARGS(&workList))) ||
			FAILED(hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, showAllocators[0].Get(), nullptr, IID_PPV_ARGS(&showList))))
			return Fail(Reason::NoDevice, hr, "the command lists");
		workList->Close();
		showList->Close();
		if (!MakePipelines())
			return false;
		MakeTimers();
		if (!flow.Init(device.Get()))
		{
			Say("error", "host: optical flow: %s", flow.Error().c_str());
			return Fail(Reason::NoDevice, E_FAIL, "the optical flow");
		}

		generator = test ? MakeTestGenerator(device.Get()) : MakeXeFgGenerator();
		if (!generator)
			return Fail(Reason::NoGenerator, E_FAIL, "the generator");
		Say("info", "host: on %ls (0x%04x:0x%04x), %s, %s process", ad.Description, ad.VendorId, ad.DeviceId, generator->Name(), start.game ? "own" : "the game's");
		return true;
	}

	bool RootSignature(ComPtr<ID3D12RootSignature>& out, uint32_t constants, uint32_t srvs, uint32_t uavs) noexcept
	{
		D3D12_DESCRIPTOR_RANGE ranges[2]{};
		ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, srvs, 0, 0, 0 };
		ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, uavs, 0, 0, srvs };
		D3D12_ROOT_PARAMETER params[2]{};
		params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		params[0].Constants = { 0, 0, constants };
		params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		params[1].DescriptorTable = { uavs != 0u ? 2u : 1u, ranges };
		D3D12_STATIC_SAMPLER_DESC sampler{};
		sampler.Filter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT;
		sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
		sampler.MaxLOD = D3D12_FLOAT32_MAX;
		D3D12_ROOT_SIGNATURE_DESC desc{ 2, params, 1, &sampler, D3D12_ROOT_SIGNATURE_FLAG_NONE };
		ComPtr<ID3DBlob> blob, error;
		HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error);
		if (SUCCEEDED(hr))
			hr = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out));
		return SUCCEEDED(hr) || Fail(Reason::NoDevice, hr, "a root signature");
	}

	bool MakePipelines() noexcept
	{
		if (!RootSignature(computeRoot, 4u, 2u, 1u) || !RootSignature(sceneRoot, 24u, 5u, 2u) || !RootSignature(drawRoot, 24u, 1u, 0u))
			return false;
		HRESULT hr = S_OK;
		const auto compute = [&](const void* code, size_t bytes, ComPtr<ID3D12PipelineState>& out, ID3D12RootSignature* root) {
			D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
			d.pRootSignature = root;
			d.CS = { code, bytes };
			return SUCCEEDED(hr = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&out)));
		};
		if (!compute(g_XemfgTake, sizeof(g_XemfgTake), takePso, computeRoot.Get()) || !compute(g_XemfgMotion, sizeof(g_XemfgMotion), motionPso, computeRoot.Get()) ||
			!compute(g_XemfgSceneMotion, sizeof(g_XemfgSceneMotion), scenePso, sceneRoot.Get()))
			return Fail(Reason::NoDevice, hr, "a compute pipeline");

		D3D12_DESCRIPTOR_HEAP_DESC h{};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
		h.NumDescriptors = kWorkDescriptors;
		h.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
		if (FAILED(hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&workHeap))))
			return Fail(Reason::NoDevice, hr, "a descriptor heap");
		h.NumDescriptors = kShowDescriptors;
		if (FAILED(hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&showHeap))))
			return Fail(Reason::NoDevice, hr, "a descriptor heap");
		h = {};
		h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
		h.NumDescriptors = kBackBuffers + 1u;
		if (FAILED(hr = device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&targetHeap))))
			return Fail(Reason::NoDevice, hr, "a descriptor heap");
		viewSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		targetSize = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
		return true;
	}

	// How long the graphics card is busy with a group, for the automatic multiplier. It goes without if there is no such thing
	void MakeTimers() noexcept
	{
		D3D12_QUERY_HEAP_DESC q{};
		q.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
		q.Count = kGroups * 2u;
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = D3D12_HEAP_TYPE_READBACK;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = kGroups * 2u * sizeof(uint64_t);
		d.Height = d.DepthOrArraySize = d.MipLevels = 1;
		d.SampleDesc.Count = 1;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(workQueue->GetTimestampFrequency(&timesPerSecond)) || timesPerSecond == 0u || FAILED(device->CreateQueryHeap(&q, IID_PPV_ARGS(&timers))) ||
			FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&times))))
			timers.Reset();
	}

	// Of a group that has been shown, so the graphics card is through with it. 0: not known
	double WorkMs(Group& g) noexcept
	{
		if (!timers || g.timed == 0u)
			return 0.0;
		const size_t at = static_cast<size_t>(&g - groups.data()) * 2u;
		const D3D12_RANGE range{ at * sizeof(uint64_t), (at + 2u) * sizeof(uint64_t) }, nothing{};
		void* data = nullptr;
		if (FAILED(times->Map(0, &range, &data)))
			return 0.0;
		uint64_t t[2]{};
		std::memcpy(t, static_cast<const uint64_t*>(data) + at, sizeof(t));
		times->Unmap(0, &nothing);
		return t[1] > t[0] ? static_cast<double>(t[1] - t[0]) * 1000.0 / static_cast<double>(timesPerSecond) : 0.0;
	}

	bool MakeDrawPipelines(DXGI_FORMAT format) noexcept
	{
		if (drawFormat == format)
			return true;
		HRESULT hr = S_OK;
		const auto draw = [&](const void* code, size_t bytes, ComPtr<ID3D12PipelineState>& out) {
			D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
			d.pRootSignature = drawRoot.Get();
			d.VS = { g_XemfgShowVs, sizeof(g_XemfgShowVs) };
			d.PS = { code, bytes };
			d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
			d.SampleMask = UINT_MAX;
			d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
			d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
			d.RasterizerState.DepthClipEnable = TRUE;
			d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
			d.NumRenderTargets = 1;
			d.RTVFormats[0] = format;
			d.SampleDesc.Count = 1;
			out.Reset();
			return SUCCEEDED(hr = device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&out)));
		};
		if (!draw(g_XemfgShowPs, sizeof(g_XemfgShowPs), copyPso) || !draw(g_XemfgShowEasuPs, sizeof(g_XemfgShowEasuPs), easuPso) ||
			!draw(g_XemfgShowRcasPs, sizeof(g_XemfgShowRcasPs), rcasPso) || !draw(g_XemfgShowMakoPs, sizeof(g_XemfgShowMakoPs), makoPso))
			return Fail(Reason::NoDevice, hr, "a graphics pipeline");
		drawFormat = format;
		return true;
	}

	// ---- What goes with the size and format of the game's picture ------------------------------------------------------------------

	ComPtr<ID3D12Resource> Texture(uint32_t w, uint32_t h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags, D3D12_HEAP_FLAGS heapFlags,
		D3D12_RESOURCE_STATES state, HRESULT& hr, uint64_t* bytes = nullptr) noexcept
	{
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = w;
		d.Height = h;
		d.DepthOrArraySize = 1;
		d.MipLevels = 1;
		d.Format = f;
		d.SampleDesc.Count = 1;
		d.Flags = flags;
		if (bytes)
			*bytes = device->GetResourceAllocationInfo(0, 1, &d).SizeInBytes;
		ComPtr<ID3D12Resource> r;
		hr = device->CreateCommittedResource(&heap, heapFlags, &d, state, nullptr, IID_PPV_ARGS(&r));
		return r;
	}

	// A handle for the front. In the game's process it is the handle itself, which the front closes
	uint64_t Give(HANDLE own) noexcept
	{
		if (!own)
			return 0u;
		if (!start.game)
			return reinterpret_cast<uint64_t>(own);
		HANDLE theirs = nullptr;
		if (!DuplicateHandle(GetCurrentProcess(), own, start.game, &theirs, 0, FALSE, DUPLICATE_SAME_ACCESS))
			theirs = nullptr;
		CloseHandle(own);
		return reinterpret_cast<uint64_t>(theirs);
	}

	bool Rebuild(uint32_t wanted) noexcept
	{
		const Request& r = block.request;
		const uint32_t w = r.width, h = r.height;
		const auto format = static_cast<DXGI_FORMAT>(r.format);
		const DXGI_FORMAT work = WorkFormat(format);
		Say("info", "host: picture %ux%u, format %u, colour space %u, api %u", w, h, r.format, r.colorSpace, static_cast<uint32_t>(block.api));
		block.reply.ok = 0u;
		StopShowing();
		if (work == DXGI_FORMAT_UNKNOWN || w < 64u || h < 64u || w > 16384u || h > 16384u)
			return Fail(Reason::Format, E_INVALIDARG, "the picture's format");
		if (!EnsureDevice())
			return false;
		if (!WaitWork(workDone, kGpuTimeoutMs) || !Idle())
			return Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "waiting for the last size");

		width = w;
		height = h;
		workFormat = work;
		readFormat = ReadFormat(format);
		colorSpace = static_cast<DXGI_COLOR_SPACE_TYPE>(r.colorSpace);
		bottomUp = (r.flags & kRequestBottomUp) != 0u;
		HRESULT hr = S_OK;
		Reply& reply = block.reply;
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			uint64_t bytes = 0u;
			slots[i] = Texture(w, h, readFormat, D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
				D3D12_HEAP_FLAG_SHARED, kCommon, hr, &bytes);
			HANDLE handle = nullptr;
			if (SUCCEEDED(hr))
				hr = device->CreateSharedHandle(slots[i].Get(), nullptr, GENERIC_ALL, nullptr, &handle);
			if (FAILED(hr))
				return Fail(Reason::NoShared, hr, "a slot");
			reply.slot[i] = Give(handle);
			reply.slotBytes[i] = bytes;
		}
		HANDLE ready = nullptr, taken = nullptr;
		readyFence.Reset();
		takenFence.Reset();
		if (FAILED(hr = device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&readyFence))) ||
			FAILED(hr = device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&takenFence))) ||
			FAILED(hr = device->CreateSharedHandle(readyFence.Get(), nullptr, GENERIC_ALL, nullptr, &ready)) ||
			FAILED(hr = device->CreateSharedHandle(takenFence.Get(), nullptr, GENERIC_ALL, nullptr, &taken)))
			return Fail(Reason::NoShared, hr, "a shared fence");
		reply.readyFence = Give(ready);
		reply.takenFence = Give(taken);

		motionWidth = (w + 1u) / 2u;
		motionHeight = (h + 1u) / 2u;
		for (auto& g : groups)
		{
			g.picture = Texture(w, h, work, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, kCommon, hr);
			for (auto& m : g.made)
				m.Reset(); // made when the multiplier asks for them
			if (FAILED(hr))
				return Fail(Reason::DeviceLost, hr, "the frames' textures");
			g.busy = false;
		}
		motion = Texture(motionWidth, motionHeight, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE,
			D3D12_RESOURCE_STATE_COPY_DEST, hr);
		if (SUCCEEDED(hr))
			depth = Texture(motionWidth, motionHeight, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, kWrite, hr);
		if (FAILED(hr))
			return Fail(Reason::DeviceLost, hr, "motion and depth");

		if (!MakeDrawPipelines(work) || !EnsureSurface())
			return false;

		generator->Destroy();
		Group& g = groups[0];
		g.allocators[0]->Reset();
		workList->Reset(g.allocators[0].Get(), nullptr);
		ClearDepth();
		std::string error;
		const bool made = generator->Create(workList.Get(), w, h, error);
		workList->Close();
		ExecuteWork();
		if (!made)
		{
			Say("error", "host: %s: %s", generator->Name(), error.c_str());
			return Fail(Reason::NoGenerator, E_FAIL, generator->Name());
		}
		flow.Reset();
		restart = true;
		pictures = 0u;
		last = block.picture.load(std::memory_order_acquire); // the ones before are of another size
		generation = wanted;
		reply.ok = 1u;
		reply.generation.store(wanted, std::memory_order_release);
		StartShowing();
		return true;
	}

	// Nothing says how far away things are, so everything is equally far
	void ClearDepth() noexcept
	{
		ID3D12DescriptorHeap* heaps[] = { workHeap.Get() };
		workList->SetDescriptorHeaps(1, heaps);
		if (!clearHeap)
		{
			D3D12_DESCRIPTOR_HEAP_DESC h{};
			h.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
			h.NumDescriptors = 1u;
			if (FAILED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&clearHeap))))
				return;
		}
		const uint32_t at = NextWork(1u);
		device->CreateUnorderedAccessView(depth.Get(), nullptr, nullptr, WorkCpu(at));
		device->CreateUnorderedAccessView(depth.Get(), nullptr, nullptr, clearHeap->GetCPUDescriptorHandleForHeapStart());
		const float value[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
		workList->ClearUnorderedAccessViewFloat(WorkGpu(at), clearHeap->GetCPUDescriptorHandleForHeapStart(), depth.Get(), value, 0, nullptr);
		const auto b = Transition(depth.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
		workList->ResourceBarrier(1, &b);
		depthFlat = true;
	}

	// ---- Making frames -------------------------------------------------------------------------------------------------------------

	uint32_t NextWork(uint32_t count) noexcept
	{
		if (workCursor + count > kWorkDescriptors)
			workCursor = 0u;
		const uint32_t at = workCursor;
		workCursor += count;
		return at;
	}
	D3D12_CPU_DESCRIPTOR_HANDLE WorkCpu(uint32_t i) const noexcept
	{
		D3D12_CPU_DESCRIPTOR_HANDLE h = workHeap->GetCPUDescriptorHandleForHeapStart();
		h.ptr += static_cast<SIZE_T>(i) * viewSize;
		return h;
	}
	D3D12_GPU_DESCRIPTOR_HANDLE WorkGpu(uint32_t i) const noexcept
	{
		D3D12_GPU_DESCRIPTOR_HANDLE h = workHeap->GetGPUDescriptorHandleForHeapStart();
		h.ptr += static_cast<UINT64>(i) * viewSize;
		return h;
	}

	void Pass(ID3D12PipelineState* pso, ID3D12Resource* in, DXGI_FORMAT inFormat, ID3D12Resource* out, const uint32_t (&constants)[4], uint32_t w, uint32_t h) noexcept
	{
		ID3D12DescriptorHeap* heaps[] = { workHeap.Get() };
		workList->SetDescriptorHeaps(1, heaps);
		workList->SetComputeRootSignature(computeRoot.Get());
		workList->SetPipelineState(pso);
		workList->SetComputeRoot32BitConstants(0, 4, constants, 0);
		const uint32_t at = NextWork(3u);
		D3D12_SHADER_RESOURCE_VIEW_DESC s{};
		s.Format = inFormat;
		s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		s.Texture2D.MipLevels = 1;
		device->CreateShaderResourceView(in, &s, WorkCpu(at));
		device->CreateShaderResourceView(nullptr, &s, WorkCpu(at + 1u));
		device->CreateUnorderedAccessView(out, nullptr, nullptr, WorkCpu(at + 2u));
		workList->SetComputeRootDescriptorTable(1, WorkGpu(at));
		workList->Dispatch((w + 7u) / 8u, (h + 7u) / 8u, 1);
	}

	// ---- The game's own depth and motion vectors (front/Scene.h) ------------------------------------------------------------------

	// Whenever the front has made others, even if this picture has none: it can't make the next ones before these are opened
	void OpenScene() noexcept
	{
		SceneTextures& shared = block.sceneTextures;
		const uint32_t made = shared.generation.load(std::memory_order_acquire);
		if (made == sceneGeneration || start.game)
			return;
		WaitWork(workDone, kGpuTimeoutMs); // it may still read the last ones
		sceneGeneration = made;
		HRESULT hr = S_OK;
		const auto open = [&](uint64_t handle, auto& out) {
			out.Reset();
			if (SUCCEEDED(hr))
				hr = device->OpenSharedHandle(reinterpret_cast<HANDLE>(static_cast<uintptr_t>(handle)), IID_PPV_ARGS(&out));
		};
		for (uint32_t i = 0; i < kSlots; ++i)
		{
			open(shared.depth[i], sceneDepth[i]);
			open(shared.motion[i], sceneMotion[i]);
		}
		open(shared.fence, sceneFence);
		sceneWidth = shared.width;
		sceneHeight = shared.height;
		if (FAILED(hr))
			sceneFence.Reset();
		shared.opened.store(made, std::memory_order_release);
		Say(FAILED(hr) ? "warn" : "info", "host: the game's depth and motion vectors, %ux%u: 0x%08x", sceneWidth, sceneHeight, static_cast<unsigned>(hr));
	}

	// What there is for this picture. Its motion vectors go to the one handed over before it, which has to be the last one made here
	SceneFrame SceneOf(uint64_t number, uint32_t slot, bool first) noexcept
	{
		OpenScene();
		SceneFrame s = block.scene[slot];
		if (s.flags != 0u && (multiplier == 1u || s.generation != sceneGeneration || !sceneFence || !Wait(sceneFence.Get(), number, slotEvent, 100u)))
			s.flags = 0u;
		if (first || number != last + 1u)
			s.flags &= ~(kSceneMotion | kSceneCamera);
		const uint32_t kind = s.flags & (kSceneDepth | kSceneMotion);
		if (kind != sceneKind && !first)
		{
			sceneKind = kind;
			if (++sceneChanges <= 20u)
				Say("info", "host: motion is %s", (kind & kSceneMotion) ? "the game's" : kind ? "estimated from the picture and the game's depth" : "estimated from the picture");
		}
		return s;
	}

	// flowed: the optical flow holds this picture's motion. first: there is no picture before it
	void ScenePass(const SceneFrame& s, uint32_t slot, bool flowed, bool first) noexcept
	{
		enum : uint32_t { kFlow = 1u, kDepth = 2u, kVectors = 4u, kReversed = 8u, kCamera = 16u, kBefore = 32u }; // of the shader
		struct Constants
		{
			uint32_t size[2], sceneSize[2];
			float toPicture[2];
			uint32_t flags, unused;
			float clipToPrevClip[16];
		} c{ { motionWidth, motionHeight }, { sceneWidth, sceneHeight }, {}, 0u, 0u, {} };
		static_assert(sizeof(Constants) == 96u);
		const bool here = (s.flags & kSceneDepth) != 0u;
		if (here)
		{
			c.toPicture[0] = s.motionScale[0] * static_cast<float>(width) / static_cast<float>(sceneWidth);
			c.toPicture[1] = s.motionScale[1] * static_cast<float>(height) / static_cast<float>(sceneHeight);
			std::memcpy(c.clipToPrevClip, s.clipToPrevClip, sizeof(c.clipToPrevClip));
		}
		const auto flag = [&](uint32_t scene, uint32_t shader) { return here && (s.flags & scene) != 0u ? shader : 0u; };
		c.flags = (flowed ? kFlow : 0u) | flag(kSceneDepth, kDepth) | flag(kSceneMotion, kVectors) | flag(kSceneReversed, kReversed) | flag(kSceneCamera, kCamera) |
			(first ? 0u : kBefore);

		ID3D12DescriptorHeap* heaps[] = { workHeap.Get() };
		workList->SetDescriptorHeaps(1, heaps);
		workList->SetComputeRootSignature(sceneRoot.Get());
		workList->SetPipelineState(scenePso.Get());
		workList->SetComputeRoot32BitConstants(0, sizeof(c) / 4u, &c, 0);
		const uint32_t at = NextWork(7u);
		struct
		{
			ID3D12Resource* resource;
			DXGI_FORMAT format;
		} const in[5] = { { flowed ? flow.Flow() : nullptr, DXGI_FORMAT_R16G16B16A16_FLOAT }, { here ? sceneDepth[slot].Get() : nullptr, DXGI_FORMAT_R32_FLOAT },
			{ here ? sceneMotion[slot].Get() : nullptr, DXGI_FORMAT_R16G16_FLOAT }, { flow.LumaOfLastFrame(), DXGI_FORMAT_R32_FLOAT },
			{ flow.LumaOfFrameBefore(), DXGI_FORMAT_R32_FLOAT } };
		for (uint32_t i = 0; i < 5u; ++i)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC v{};
			v.Format = in[i].format;
			v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
			v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			v.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(in[i].resource, &v, WorkCpu(at + i));
		}
		device->CreateUnorderedAccessView(motion.Get(), nullptr, nullptr, WorkCpu(at + 5u));
		device->CreateUnorderedAccessView(depth.Get(), nullptr, nullptr, WorkCpu(at + 6u));
		workList->SetComputeRootDescriptorTable(1, WorkGpu(at));
		D3D12_RESOURCE_BARRIER b[2] = { Transition(motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kWrite), Transition(depth.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kWrite) };
		workList->ResourceBarrier(2, b);
		workList->Dispatch((motionWidth + 7u) / 8u, (motionHeight + 7u) / 8u, 1);
		b[0] = Transition(motion.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
		b[1] = Transition(depth.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
		workList->ResourceBarrier(2, b);
		depthFlat = !here;
	}

	uint64_t ExecuteWork() noexcept
	{
		ID3D12CommandList* lists[] = { workList.Get() };
		workQueue->ExecuteCommandLists(1, lists);
		workQueue->Signal(workFence.Get(), ++workDone);
		return workDone;
	}

	static bool Wait(ID3D12Fence* fence, uint64_t value, HANDLE event, DWORD ms) noexcept
	{
		if (fence->GetCompletedValue() >= value)
			return true;
		ResetEvent(event);
		if (FAILED(fence->SetEventOnCompletion(value, event)))
			return false;
		WaitForSingleObject(event, ms);
		return fence->GetCompletedValue() >= value;
	}
	bool WaitWork(uint64_t value, DWORD ms) noexcept { return !workFence || Wait(workFence.Get(), value, workEvent, ms); }

	void Take(uint64_t number) noexcept
	{
		const uint32_t slot = static_cast<uint32_t>(number % kSlots);
		if (block.pictureGeneration[slot].load(std::memory_order_acquire) != generation)
			return;
		const int64_t at = block.pictureTime[slot].load(std::memory_order_acquire);
		// The game's queue is behind its copy when this passes. Not waited for on the GPU: a game that never gets there must not hold it
		if (!Wait(readyFence.Get(), number, slotEvent, 250u))
		{
			block.late.fetch_add(1u, std::memory_order_relaxed);
			restart = true;
			workQueue->Signal(takenFence.Get(), number); // the front may write to its slot again
			return;
		}
		if (readyFence->GetCompletedValue() == UINT64_MAX || FAILED(device->GetDeviceRemovedReason()))
		{
			Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "the game's picture");
			return;
		}

		Group* group = nullptr;
		{
			// The other group may still be on its way to the display. That's what keeps the game from running ahead
			std::unique_lock guard(groupMutex);
			Group& next = groups[pictures % kGroups];
			if (!groupFree.wait_for(guard, std::chrono::milliseconds(500), [&] { return !next.busy || quitShowing; }) || quitShowing)
			{
				restart = true;
				workQueue->Signal(takenFence.Get(), number);
				return;
			}
			group = &next;
		}
		Group& g = *group;
		for (uint32_t i = 0u; i + 1u < multiplier; ++i)
		{
			HRESULT hr = S_OK;
			if (!g.made[i])
				g.made[i] = Texture(width, height, workFormat, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_HEAP_FLAG_NONE, kCommon, hr);
			if (FAILED(hr))
			{
				Fail(Reason::DeviceLost, hr, "the frames' textures");
				return;
			}
		}
		const bool first = restart || pictures == 0u;
		const double sinceLast = lastAt != 0 && at > lastAt ? static_cast<double>(at - lastAt) * 1000.0 / static_cast<double>(TicksPerSecond()) : 0.0;
		const bool alone = hitch.Is(sinceLast);
		if (alone)
			hitches.fetch_add(1u, std::memory_order_relaxed);
		if (g.timed == multiplier && multiplier > 1u && Settings().multiplier == 0u) // of the last time these textures were used
			automatic.Next(sinceLast, static_cast<double>(block.held.load(std::memory_order_relaxed)) * 1000.0 / static_cast<double>(TicksPerSecond()), WorkMs(g),
				refreshHz, Settings().limitToDisplay);
		g.timed = 0u;

		const SceneFrame scene = SceneOf(number, slot, first);

		// The picture out of its slot, which is free again when this is done
		if (!Begin(g, 0u))
		{
			Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "a command list");
			return;
		}
		if (timers)
			workList->EndQuery(timers.Get(), D3D12_QUERY_TYPE_TIMESTAMP, static_cast<UINT>(&g - groups.data()) * 2u);
		D3D12_RESOURCE_BARRIER b[2] = { Transition(g.picture.Get(), kCommon, kWrite), Transition(slots[slot].Get(), kCommon, kRead) };
		workList->ResourceBarrier(2, b);
		const uint32_t take[4] = { width, height, bottomUp ? 1u : 0u, 0u };
		Pass(takePso.Get(), slots[slot].Get(), readFormat, g.picture.Get(), take, width, height);
		b[0] = Transition(g.picture.Get(), kWrite, multiplier > 1u ? kRead : kCommon);
		b[1] = Transition(slots[slot].Get(), kRead, kCommon);
		workList->ResourceBarrier(2, b);

		uint32_t frames = 1u;
		if (multiplier == 1u)
		{
			workList->Close();
			g.done[0] = ExecuteWork();
			workQueue->Signal(takenFence.Get(), number);
		}
		else if (!Make(g, number, scene, slot, first, alone, frames))
			return;
		g.frames = frames;
		g.at = at;
		g.number = number;
		restart = false;
		++pictures;
		{
			std::scoped_lock guard(groupMutex);
			g.busy = true;
			waiting.push_back(&g);
		}
		groupReady.notify_one();
		Measure(at);
	}

	// The frames from the picture before to this one, behind it in the open list. alone: the generator sees the picture, but nothing is shown
	// between the two. frames: how many the group has, 1 when there is nothing between them. False: off for this session
	bool Make(Group& g, uint64_t number, const SceneFrame& scene, uint32_t slot, bool first, bool alone, uint32_t& frames) noexcept
	{
		if (first)
			flow.Reset();
		const bool sceneHere = (scene.flags & kSceneDepth) != 0u, vectors = (scene.flags & kSceneMotion) != 0u;
		D3D12_RESOURCE_BARRIER s[2]{};
		if (sceneHere)
		{
			s[0] = Transition(sceneDepth[slot].Get(), kCommon, kRead);
			s[1] = Transition(sceneMotion[slot].Get(), kCommon, kRead);
			workList->ResourceBarrier(2, s);
		}
		flow.KeepOnly(vectors); // the game knows its motion better. The picture is kept for the one after a frame without
		const auto encoding = workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? OpticalFlowDx12::Encoding::ScRgb :
			colorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 ? OpticalFlowDx12::Encoding::Pq : OpticalFlowDx12::Encoding::Srgb;
		const bool dispatched = flow.Dispatch(workList.Get(), g.picture.Get(), workFormat, sceneHere ? sceneDepth[slot].Get() : nullptr,
			sceneHere ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_UNKNOWN, !sceneHere || (scene.flags & kSceneReversed) != 0u, encoding);
		const bool flowed = dispatched && flow.FlowValid(), valid = flowed || (dispatched && vectors);
		D3D12_RESOURCE_BARRIER b{};
		if ((sceneHere || !depthFlat) && dispatched)
			ScenePass(scene, slot, flowed, first);
		else
		{
			b = Transition(motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST, kWrite);
			workList->ResourceBarrier(1, &b);
			const uint32_t move[4] = { motionWidth, motionHeight, flowed ? 1u : 0u, 0u };
			Pass(motionPso.Get(), flowed ? flow.Flow() : g.picture.Get(), flowed ? DXGI_FORMAT_R16G16B16A16_FLOAT : workFormat, motion.Get(), move, motionWidth, motionHeight);
			b = Transition(motion.Get(), kWrite, D3D12_RESOURCE_STATE_COPY_DEST);
			workList->ResourceBarrier(1, &b);
		}
		if (sceneHere)
		{
			for (auto& t : s)
				std::swap(t.Transition.StateBefore, t.Transition.StateAfter);
			workList->ResourceBarrier(2, s);
		}

		GeneratorInputs in{};
		in.picture = g.picture.Get();
		in.motion = motion.Get();
		in.depth = depth.Get();
		in.width = width;
		in.height = height;
		in.motionWidth = motionWidth;
		in.motionHeight = motionHeight;
		in.restart = first;
		if (sceneHere)
		{
			in.nearPlane = scene.nearPlane;
			in.farPlane = scene.farPlane;
			in.verticalFov = scene.verticalFov;
		}

		// Each frame has a list of its own, so the first can be shown while the others are made
		uint32_t made = 0u;
		const uint32_t end = alone ? 2u : multiplier;
		for (uint32_t i = 1u; i < end; ++i)
		{
			if (i > 1u && !Begin(g, i - 1u))
			{
				Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "a command list");
				return false;
			}
			ID3D12Resource* frame = g.made[i - 1u].Get();
			b = Transition(frame, kCommon, kWrite);
			workList->ResourceBarrier(1, &b);
			const bool ok = generator->Make(workList.Get(), in, frame, i, multiplier - 1u);
			b = Transition(frame, kWrite, kCommon);
			workList->ResourceBarrier(1, &b);
			if (i + 1u == end || !ok)
			{
				b = Transition(g.picture.Get(), kRead, kCommon);
				workList->ResourceBarrier(1, &b);
				if (timers)
				{
					const UINT at = static_cast<UINT>(&g - groups.data()) * 2u;
					workList->EndQuery(timers.Get(), D3D12_QUERY_TYPE_TIMESTAMP, at + 1u);
					workList->ResolveQueryData(timers.Get(), D3D12_QUERY_TYPE_TIMESTAMP, at, 2u, times.Get(), at * sizeof(uint64_t));
					g.timed = ok && !first && !alone ? multiplier : 0u;
				}
			}
			workList->Close();
			g.done[i - 1u] = ExecuteWork();
			if (i == 1u)
				workQueue->Signal(takenFence.Get(), number);
			if (!ok)
			{
				if (++failures < 8u)
					break;
				Fail(Reason::Generation, E_FAIL, generator->Name());
				return false;
			}
			failures = 0u;
			made = i;
		}

		// After a cut or a pause there is nothing between the pictures: the newer one stands alone
		if (first || alone || !valid || made + 1u != multiplier)
			g.done[0] = workDone;
		else
		{
			g.done[multiplier - 1u] = workDone;
			frames = multiplier;
		}
		return true;
	}

	bool Begin(Group& g, uint32_t list) noexcept
	{
		return SUCCEEDED(g.allocators[list]->Reset()) && SUCCEEDED(workList->Reset(g.allocators[list].Get(), nullptr));
	}

	void Measure(int64_t at) noexcept
	{
		const double toMs = 1000.0 / static_cast<double>(TicksPerSecond());
		if (lastAt != 0 && at > lastAt)
		{
			const double ms = static_cast<double>(at - lastAt) * toMs;
			if (ms < 250.0)
				gameMs = gameMs == 0.0 ? ms : gameMs + (ms - gameMs) * 0.05;
		}
		lastAt = at;
		block.gameMs.store(static_cast<float>(gameMs), std::memory_order_relaxed);
		if ((pictures & 63u) != 1u && !limitStale)
			return;
		limitStale = false;
		refreshHz = RefreshRate(Window());
		block.minimumInterval.store(Settings().limitToDisplay && multiplier > 1u ? MinimumInterval(refreshHz, multiplier, TicksPerSecond()) : 0,
			std::memory_order_release);
	}

	// ---- Showing them --------------------------------------------------------------------------------------------------------------

	bool EnsureSurface() noexcept
	{
		WantedSurface(surfaceWidth, surfaceHeight);
		HRESULT hr = S_OK;
		if (surface)
		{
			ReleaseBackBuffers();
			hr = surface->ResizeBuffers(kBackBuffers, surfaceWidth, surfaceHeight, workFormat, 0);
			if (FAILED(hr))
				return Fail(Reason::NoSurface, hr, "ResizeBuffers");
		}
		else
		{
			const HMODULE dcomp = LoadLibraryExW(L"dcomp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
			const auto createHandle = dcomp ? reinterpret_cast<decltype(&DCompositionCreateSurfaceHandle)>(GetProcAddress(dcomp, "DCompositionCreateSurfaceHandle")) : nullptr;
			ComPtr<IDXGIFactoryMedia> media;
			if (!createHandle || FAILED(hr = dxgi.As(&media)))
				return Fail(Reason::NoSurface, hr, "DirectComposition");
			HANDLE handle = nullptr;
			if (FAILED(hr = createHandle(COMPOSITIONOBJECT_ALL_ACCESS, nullptr, &handle)))
				return Fail(Reason::NoSurface, hr, "DCompositionCreateSurfaceHandle");
			DXGI_SWAP_CHAIN_DESC1 d{};
			d.Width = surfaceWidth;
			d.Height = surfaceHeight;
			d.Format = workFormat;
			d.SampleDesc.Count = 1;
			d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
			d.BufferCount = kBackBuffers;
			d.Scaling = DXGI_SCALING_STRETCH;
			d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
			d.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
			ComPtr<IDXGISwapChain1> chain;
			hr = media->CreateSwapChainForCompositionSurfaceHandle(showQueue.Get(), handle, &d, nullptr, &chain);
			if (SUCCEEDED(hr))
				hr = chain.As(&surface);
			if (FAILED(hr))
			{
				CloseHandle(handle);
				return Fail(Reason::NoSurface, hr, "CreateSwapChainForCompositionSurfaceHandle");
			}
			block.reply.surface = Give(handle);
		}
		block.surfaceWidth.store(surfaceWidth, std::memory_order_release);
		block.surfaceHeight.store(surfaceHeight, std::memory_order_release);
		UINT support = 0u;
		if (SUCCEEDED(surface->CheckColorSpaceSupport(colorSpace, &support)) && (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) != 0u)
			surface->SetColorSpace1(colorSpace);
		return MakeTargets();
	}

	// The window's size when it is filled here, else the picture's, which the compositor stretches
	void WantedSurface(uint32_t& w, uint32_t& h) const noexcept
	{
		const uint32_t cw = block.clientWidth.load(std::memory_order_acquire), ch = block.clientHeight.load(std::memory_order_acquire);
		const bool larger = Settings().upscale && cw >= width && ch >= height && cw <= width * 4u && ch <= height * 4u;
		w = larger ? cw : width;
		h = larger ? ch : height;
	}

	void ReleaseBackBuffers() noexcept
	{
		for (auto& b : backBuffers)
			b.Reset();
		scaled.Reset();
	}

	bool MakeTargets() noexcept
	{
		HRESULT hr = S_OK;
		D3D12_CPU_DESCRIPTOR_HANDLE at = targetHeap->GetCPUDescriptorHandleForHeapStart();
		for (uint32_t i = 0; i < kBackBuffers; ++i, at.ptr += targetSize)
		{
			if (FAILED(hr = surface->GetBuffer(i, IID_PPV_ARGS(&backBuffers[i]))))
				return Fail(Reason::NoSurface, hr, "GetBuffer");
			device->CreateRenderTargetView(backBuffers[i].Get(), nullptr, at);
		}
		if (surfaceWidth != width || surfaceHeight != height)
		{
			scaled = Texture(surfaceWidth, surfaceHeight, workFormat, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_HEAP_FLAG_NONE,
				D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, hr);
			if (FAILED(hr))
				return Fail(Reason::NoSurface, hr, "the scaled picture");
			device->CreateRenderTargetView(scaled.Get(), nullptr, at);
		}
		return true;
	}

	bool Idle() noexcept
	{
		return !showFence || showEvent == nullptr || Wait(showFence.Get(), showDone, showEvent, kGpuTimeoutMs);
	}

	void StartShowing() noexcept
	{
		quitShowing = false;
		waiting.clear();
		try
		{
			showing = std::thread([this] { Show(); });
		}
		catch (...)
		{
			Fail(Reason::NoSurface, E_FAIL, "the showing thread");
		}
	}

	void StopShowing() noexcept
	{
		{
			std::scoped_lock guard(groupMutex);
			quitShowing = true;
		}
		groupReady.notify_all();
		groupFree.notify_all();
		if (showing.joinable())
			showing.join();
		waiting.clear();
		for (auto& g : groups)
			g.busy = false;
	}

	void Show() noexcept
	{
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
		Clock clock;
		Pacer pacer(TicksPerSecond());
		for (;;)
		{
			Group* g = nullptr;
			{
				std::unique_lock guard(groupMutex);
				groupReady.wait(guard, [&] { return quitShowing || !waiting.empty(); });
				if (quitShowing)
					return;
				g = waiting.front();
				waiting.erase(waiting.begin());
			}
			bool shownAny = false;
			if (Wait(workFence.Get(), g->done[0], frameEvent, kGpuTimeoutMs))
			{
				const int64_t ready = Now();
				if (g->frames == 1u)
					pacer.Reset();
				const GroupPlan plan = pacer.Plan(g->at, ready, g->frames);
				for (uint32_t i = 0; i < g->frames && !quitShowing; ++i)
				{
					const int64_t due = plan.first + plan.step * static_cast<int64_t>(i);
					if (!Wait(workFence.Get(), g->done[i], frameEvent, kGpuTimeoutMs))
						break;
					clock.Until(due);
					ID3D12Resource* frame = i + 1u == g->frames ? g->picture.Get() : g->made[i].Get();
					if (!Draw(frame))
						break;
					Record(*g, i, due, ready);
					shownAny = true;
				}
				block.gpuMs.store(static_cast<float>(static_cast<double>(ready - g->at) * 1000.0 / static_cast<double>(TicksPerSecond())), std::memory_order_relaxed);
			}
			else
				Say("warn", "host: picture %llu took the GPU over %u ms", static_cast<unsigned long long>(g->number), kGpuTimeoutMs);
			// Its textures are written again after this. Two seconds aren't always enough: the display may be asleep
			while (!Idle() && !quitShowing && SUCCEEDED(device->GetDeviceRemovedReason()))
				Say("warn", "host: the display is over %u ms behind", kGpuTimeoutMs);
			{
				std::scoped_lock guard(groupMutex);
				g->busy = false;
			}
			groupFree.notify_all();
			// Unless it was turned off meanwhile
			uint32_t starting = static_cast<uint32_t>(HostState::Starting);
			if (shownAny && !failed && block.state.compare_exchange_strong(starting, static_cast<uint32_t>(HostState::Showing), std::memory_order_acq_rel))
				Say("info", "host: showing, %u frames for a picture", g->frames);
		}
	}

	void Record(const Group& g, uint32_t index, int64_t due, int64_t ready) noexcept
	{
		const int64_t now = Now();
		block.beat.fetch_add(1u, std::memory_order_acq_rel);
		block.shown.fetch_add(1u, std::memory_order_relaxed);
		if (index + 1u != g.frames)
			block.generated.fetch_add(1u, std::memory_order_relaxed);
		const double toMs = 1000.0 / static_cast<double>(TicksPerSecond());
		if (lastShown != 0)
		{
			const double ms = static_cast<double>(now - lastShown) * toMs;
			if (ms < 250.0)
			{
				shownMs = shownMs == 0.0 ? ms : shownMs + (ms - shownMs) * 0.02;
				const double off = std::fabs(ms - shownMs) / (shownMs > 0.0 ? shownMs : 1.0) * 100.0;
				uneven += (off - uneven) * 0.02;
			}
		}
		lastShown = now;
		block.shownMs.store(static_cast<float>(shownMs), std::memory_order_relaxed);
		block.unevenPercent.store(static_cast<float>(uneven), std::memory_order_relaxed);

		// XEMFG_STANDALONE_RECORD: every frame with its times, for the tests and for a report about stutter
		if (!recordChecked)
		{
			recordChecked = true;
			wchar_t path[MAX_PATH]{};
			const DWORD n = GetEnvironmentVariableW(L"XEMFG_STANDALONE_RECORD", path, MAX_PATH);
			if (n > 0u && n < MAX_PATH && (record = _wfsopen(path, L"w", _SH_DENYWR)) != nullptr) // it's read while it is written
				std::fprintf(record, "picture,frame,frames,game_ms,ready_ms,due_ms,shown_ms\n");
		}
		if (record)
		{
			std::fprintf(record, "%llu,%u,%u,%.4f,%.4f,%.4f,%.4f\n", static_cast<unsigned long long>(g.number), index + 1u, g.frames,
				static_cast<double>(g.at) * toMs, static_cast<double>(ready) * toMs, static_cast<double>(due) * toMs, static_cast<double>(now) * toMs);
			std::fflush(record);
		}
	}

	bool Draw(ID3D12Resource* frame) noexcept
	{
		const HostSettings now = Settings();
		// The window may have another size by now
		uint32_t w = 0u, h = 0u;
		WantedSurface(w, h);
		if (w != surfaceWidth || h != surfaceHeight)
		{
			if (!Idle() || !EnsureSurface())
				return false;
		}
		const uint32_t turn = static_cast<uint32_t>(showDone % std::size(showAllocators));
		if (showDone >= std::size(showAllocators) && !Wait(showFence.Get(), showDone - std::size(showAllocators) + 1u, showEvent, kGpuTimeoutMs))
			return SUCCEEDED(device->GetDeviceRemovedReason()) ? false : Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "showing");
		if (FAILED(showAllocators[turn]->Reset()) || FAILED(showList->Reset(showAllocators[turn].Get(), nullptr)))
			return Fail(Reason::DeviceLost, device->GetDeviceRemovedReason(), "showing");

		const UINT index = surface->GetCurrentBackBufferIndex();
		ID3D12Resource* back = backBuffers[index].Get();
		if (!scaled)
		{
			D3D12_RESOURCE_BARRIER b[2] = { Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST),
				Transition(frame, kCommon, D3D12_RESOURCE_STATE_COPY_SOURCE) };
			showList->ResourceBarrier(2, b);
			showList->CopyResource(back, frame);
			b[0] = Transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
			b[1] = Transition(frame, D3D12_RESOURCE_STATE_COPY_SOURCE, kCommon);
			showList->ResourceBarrier(2, b);
		}
		else if (now.scaler == Scaler::Mako || workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT) // FSR 1 is made for values from 0 to 1
		{
			D3D12_RESOURCE_BARRIER b[2] = { Transition(frame, kCommon, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
				Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET) };
			showList->ResourceBarrier(2, b);
			DrawPass(makoPso.Get(), frame, index, turn * 2u, now.sharpness);
			std::swap(b[0].Transition.StateBefore, b[0].Transition.StateAfter);
			std::swap(b[1].Transition.StateBefore, b[1].Transition.StateAfter);
			showList->ResourceBarrier(2, b);
		}
		else
		{
			D3D12_RESOURCE_BARRIER b[2] = { Transition(frame, kCommon, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
				Transition(scaled.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET) };
			showList->ResourceBarrier(2, b);
			DrawPass(easuPso.Get(), frame, kBackBuffers, turn * 2u, 0);
			b[0] = Transition(scaled.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
			b[1] = Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
			showList->ResourceBarrier(2, b);
			DrawPass(now.sharpness > 0 ? rcasPso.Get() : copyPso.Get(), scaled.Get(), index, turn * 2u + 1u, now.sharpness);
			b[0] = Transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
			b[1] = Transition(frame, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, kCommon);
			showList->ResourceBarrier(2, b);
		}
		if (menuOpen)
			DrawMenu(back, index);
		showList->Close();
		ID3D12CommandList* lists[] = { showList.Get() };
		showQueue->ExecuteCommandLists(1, lists);
		const HRESULT hr = surface->Present(now.vsync ? 1u : 0u, 0u);
		showQueue->Signal(showFence.Get(), ++showDone);
		if (FAILED(hr))
			return Fail(Reason::DeviceLost, hr, "Present");
		return true;
	}

	void DrawMenu(ID3D12Resource* back, uint32_t index) noexcept
	{
		D3D12_CPU_DESCRIPTOR_HANDLE rtv = targetHeap->GetCPUDescriptorHandleForHeapStart();
		rtv.ptr += static_cast<SIZE_T>(index) * targetSize;
		auto b = Transition(back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
		showList->ResourceBarrier(1, &b);
		const MenuColors colors = workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? MenuColors::ScRgb :
			colorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 ? MenuColors::Pq : MenuColors::Srgb;
		HostSettings s = Settings();
		bool generated = on;
		const bool before = generated;
		menu.Draw(device.Get(), showQueue.Get(), showList.Get(), rtv, workFormat, surfaceWidth, surfaceHeight, colors, block, s, generated);
		if (generated != before)
			on = generated;
		{
			std::scoped_lock guard(settingsMutex);
			settings = Clamped(s);
		}
		b = Transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
		showList->ResourceBarrier(1, &b);
	}

	void DrawPass(ID3D12PipelineState* pso, ID3D12Resource* in, uint32_t target, uint32_t view, int sharpness) noexcept
	{
		struct Constants
		{
			float easu[16];
			float rcas[4];
			float toShare[2];
			float mako;
			uint32_t halfFloats;
		} c{};
		static_assert(sizeof(Constants) == 96u);
		const float iw = static_cast<float>(width), ih = static_cast<float>(height), ow = static_cast<float>(surfaceWidth), oh = static_cast<float>(surfaceHeight);
		// FsrEasuCon and FsrRcasCon of third_party/fsr1/ffx_fsr1.h
		const float easu[16] = { iw / ow, ih / oh, 0.5f * iw / ow - 0.5f, 0.5f * ih / oh - 0.5f, 1.0f / iw, 1.0f / ih, 1.0f / iw, -1.0f / ih,
			-1.0f / iw, 2.0f / ih, 1.0f / iw, 2.0f / ih, 0.0f, 4.0f / ih, 0.0f, 0.0f };
		std::memcpy(c.easu, easu, sizeof(easu));
		c.rcas[0] = std::exp2f(-2.0f * (1.0f - static_cast<float>(sharpness) / 100.0f));
		c.toShare[0] = 1.0f / ow;
		c.toShare[1] = 1.0f / oh;
		c.mako = static_cast<float>(sharpness) / 100.0f;
		c.halfFloats = workFormat == DXGI_FORMAT_R16G16B16A16_FLOAT ? 1u : 0u;

		D3D12_CPU_DESCRIPTOR_HANDLE rtv = targetHeap->GetCPUDescriptorHandleForHeapStart();
		rtv.ptr += static_cast<SIZE_T>(target) * targetSize;
		const D3D12_VIEWPORT viewport{ 0.0f, 0.0f, ow, oh, 0.0f, 1.0f };
		const D3D12_RECT rect{ 0, 0, static_cast<LONG>(surfaceWidth), static_cast<LONG>(surfaceHeight) };
		D3D12_SHADER_RESOURCE_VIEW_DESC s{};
		s.Format = workFormat;
		s.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		s.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		s.Texture2D.MipLevels = 1;
		D3D12_CPU_DESCRIPTOR_HANDLE cpu = showHeap->GetCPUDescriptorHandleForHeapStart();
		cpu.ptr += static_cast<SIZE_T>(view) * viewSize;
		D3D12_GPU_DESCRIPTOR_HANDLE gpu = showHeap->GetGPUDescriptorHandleForHeapStart();
		gpu.ptr += static_cast<UINT64>(view) * viewSize;
		device->CreateShaderResourceView(in, &s, cpu);
		ID3D12DescriptorHeap* heaps[] = { showHeap.Get() };
		showList->SetDescriptorHeaps(1, heaps);
		showList->SetGraphicsRootSignature(drawRoot.Get());
		showList->SetPipelineState(pso);
		showList->SetGraphicsRoot32BitConstants(0, 24, &c, 0);
		showList->SetGraphicsRootDescriptorTable(1, gpu);
		showList->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
		showList->RSSetViewports(1, &viewport);
		showList->RSSetScissorRects(1, &rect);
		showList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
		showList->DrawInstanced(3, 1, 0, 0);
	}

	void Stop() noexcept
	{
		if (stopped)
			return;
		stopped = true;
		StopShowing();
		const bool idle = WaitWork(workDone, kGpuTimeoutMs) && Idle();
		if (generator)
			generator->Destroy();
		menu.Stop();
		if (record)
			std::fclose(record);
		record = nullptr;
		Say("info", "host: stopped after %llu frames (%llu generated, %u hitches), GPU idle %d", static_cast<unsigned long long>(block.shown.load()),
			static_cast<unsigned long long>(block.generated.load()), hitches.load(), idle ? 1 : 0);
		for (HANDLE* e : { &workEvent, &slotEvent, &showEvent, &frameEvent })
		{
			if (*e)
				CloseHandle(*e);
			*e = nullptr;
		}
	}

	static constexpr uint32_t kWorkDescriptors = 256u; // a group takes under 16
	static constexpr uint32_t kShowDescriptors = 16u;

	HostStart start;
	Block& block;
	HostLogFn log;
	mutable std::mutex settingsMutex;
	HostSettings settings{}, saved{}; // the menu changes the first one, on the thread that shows
	std::atomic<bool> on{ false }, menuOpen{ false }, failed{ false };
	bool working = false, savedOn = false, limitStale = true, restart = true, toggleDown = false, menuDown = false, stopped = false;
	uint32_t multiplier = 0u; // of the next picture. 1: nothing is generated
	uint32_t generation = 0u, failures = 0u;
	Menu menu;
	uint64_t last = 0u, pictures = 0u;

	ComPtr<IDXGIFactory4> dxgi;
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12InfoQueue> messages;
	UINT64 message = 0u;
	ComPtr<ID3D12CommandQueue> workQueue, showQueue;
	ComPtr<ID3D12Fence> workFence, showFence, readyFence, takenFence;
	HANDLE workEvent = nullptr, slotEvent = nullptr, showEvent = nullptr, frameEvent = nullptr;
	uint64_t workDone = 0u, showDone = 0u;
	ComPtr<ID3D12GraphicsCommandList> workList, showList;
	ComPtr<ID3D12CommandAllocator> showAllocators[4];
	ComPtr<ID3D12RootSignature> computeRoot, sceneRoot, drawRoot;
	ComPtr<ID3D12PipelineState> takePso, motionPso, scenePso, copyPso, easuPso, rcasPso, makoPso;
	ComPtr<ID3D12QueryHeap> timers;
	ComPtr<ID3D12Resource> times;
	uint64_t timesPerSecond = 0u;
	DXGI_FORMAT drawFormat = DXGI_FORMAT_UNKNOWN;
	ComPtr<ID3D12DescriptorHeap> workHeap, showHeap, targetHeap, clearHeap;
	uint32_t viewSize = 0u, targetSize = 0u, workCursor = 0u;

	uint32_t width = 0u, height = 0u, motionWidth = 0u, motionHeight = 0u;
	DXGI_FORMAT workFormat = DXGI_FORMAT_UNKNOWN, readFormat = DXGI_FORMAT_UNKNOWN;
	DXGI_COLOR_SPACE_TYPE colorSpace = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709;
	bool bottomUp = false;
	ComPtr<ID3D12Resource> slots[kSlots], motion, depth;
	bool depthFlat = true; // nothing but one value in it
	ComPtr<ID3D12Resource> sceneDepth[kSlots], sceneMotion[kSlots];
	ComPtr<ID3D12Fence> sceneFence;
	uint32_t sceneGeneration = 0u, sceneWidth = 0u, sceneHeight = 0u, sceneKind = 0u, sceneChanges = 0u;
	OpticalFlowDx12 flow;
	std::unique_ptr<Generator> generator;

	ComPtr<IDXGISwapChain3> surface;
	ComPtr<ID3D12Resource> backBuffers[kBackBuffers], scaled;
	uint32_t surfaceWidth = 0u, surfaceHeight = 0u;

	std::array<Group, kGroups> groups;
	std::mutex groupMutex;
	std::condition_variable groupReady, groupFree;
	std::vector<Group*> waiting;
	std::atomic<bool> quitShowing{ false };
	std::thread showing;

	Hitch hitch;
	AutoMultiplier automatic;
	std::atomic<uint32_t> hitches{ 0u };
	double refreshHz = 0.0;
	int64_t lastAt = 0, lastShown = 0;
	double gameMs = 0.0, shownMs = 0.0, uneven = 0.0;
	bool recordChecked = false;
	std::FILE* record = nullptr;
};
} // namespace

bool RunHost(const HostStart& start, HostLogFn log) noexcept
{
	if (start.bytes != sizeof(HostStart) || !start.block || !start.wake || start.block->magic != kMagic || start.block->version != kVersion ||
		start.block->bytes != sizeof(Block))
		return false;
	try
	{
		StartPluginBridge(start.ini);
		auto host = std::make_unique<Host>(start, log);
		return host->Run();
	}
	catch (...)
	{
		start.block->reason.store(static_cast<uint32_t>(Reason::NoDevice), std::memory_order_release);
		start.block->state.store(static_cast<uint32_t>(HostState::Failed), std::memory_order_release);
		return false;
	}
}

} // namespace xemfg_standalone
