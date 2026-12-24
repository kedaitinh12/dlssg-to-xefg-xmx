// SPDX-License-Identifier: GPL-3.0-or-later
//
// This mod's dll with Intel's libxess_fg.dll, called as Streamline calls it, on Windows' software renderer. The game is a made-up scene that is
// known at every moment, so what a generated frame should have been is known, too.
//
//   end_to_end <the mod's dll> [-set Key=Value]... [-size 640x360] [-motion half|full] [-bits 10|8] [-depth inverted|normal] [-frames 1]
//              [-hudless] [-status text]... [-settle 60] [-save file] [-against file] [-atmost levels percent] [-better 4.5,12,30] [-menu] [-parts]
//              [-debug] [-gbv] [-look] [-camera]
//
// -set       a setting by its name in OptiScaler.ini. The dll reads them once, so a run each
// -status    fails unless the mod's menu says this. It gets as many seconds for that as -settle says: the mod makes and learns things on the side
// -save      the frames, for another run's -against, which says how far they are apart, and with -atmost fails when it is more
// -better    fails unless they are nearer to the real ones than this: everywhere, near the interface, around the disc
// -menu      all that the menu says
// -parts     how far each part of the interface and what is beside it are from the real picture, and from what else could be there
// -look      OptiScaler's way instead: XeFG's swap chain in the place of the game's, and a game that is looked around in (swapchain.h), for
//            Frame Warp. Without -set HostFrameWarp=1 nothing may be turned. -camera: the game's camera goes along
// -debug     Direct3D's debug layer listens, and fails for its errors. -gbv: with its checks on the GPU as well

#include "../../src/NGX.h"
#include "../../src/optiscaler_plugin.h"
#include "../../src/standalone/Edges.h"

#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using Microsoft::WRL::ComPtr;

// ---- The settings and the menu, which OptiScaler has in a game ------------------------------------------------------------------------------

struct OptiPlugin
{
	std::map<std::string, std::string> settings;
	OptiDrawTabFn draw = nullptr;
	void* user = nullptr;
	std::vector<std::string> shown; // what the tab says, a line for each widget. What is beside another one is on its line
	bool beside = false;
};

namespace
{
OptiPlugin gPlugin;

std::string Lower(std::string s)
{
	for (char& c : s) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
	return s;
}
const std::string* Setting(const char* key)
{
	const auto it = gPlugin.settings.find(Lower(key ? key : ""));
	return it == gPlugin.settings.end() ? nullptr : &it->second;
}
void Show(const char* text)
{
	if (gPlugin.beside && !gPlugin.shown.empty()) gPlugin.shown.back() += std::string(" | ") + (text ? text : "");
	else gPlugin.shown.push_back(text ? text : "");
	gPlugin.beside = false;
}

OptiPluginApi MakeApi()
{
	OptiPluginApi a{};
	a.size = sizeof(a);
	a.version = OPTI_PLUGIN_API_VERSION;
	a.RegisterTab = [](OptiPlugin* p, const char*, const char*, OptiDrawTabFn draw, void* user) { if (!p->draw) { p->draw = draw; p->user = user; } return true; };
	a.Section = [](const char* t) { Show(t); };
	a.Separator = [] {};
	a.SameLine = [] { gPlugin.beside = true; };
	a.Spacing = [] {};
	a.Disabled = [](bool) {};
	a.ItemTooltip = [](const char*) {};
	a.ItemDeactivatedAfterEdit = [] { return false; };
	a.Text = [](const char* t) { Show(t); };
	a.TextDisabled = [](const char* t) { Show(t); };
	a.TextColored = [](float, float, float, float, const char* t) { Show(t); };
	a.Button = [](const char* t) { return t && t[0] == '>' && std::strstr(t, "##grp_") != nullptr; }; // opens what is folded up
	a.Checkbox = [](const char* t, bool* v) { Show(((*v ? "[x] " : "[ ] ") + std::string(t)).c_str()); return false; };
	a.SliderFloat = [](const char*, float*, float, float, const char*) { return false; };
	a.SliderInt = [](const char*, int32_t*, int32_t, int32_t, const char*) { return false; };
	a.Combo = [](const char* t, int32_t* v, const char* const* items, int32_t n, const bool*) {
		Show((std::string(t) + ": " + (*v >= 0 && *v < n ? items[*v] : "?")).c_str());
		return false;
	};
	a.InputText = [](const char*, char*, size_t) { return false; };
	a.ColorEdit = [](const char*, float*, bool) { return false; };
	a.IsMenuOpen = [] { return true; };
	a.GetBool = [](OptiPlugin*, const char* key, bool fallback) { const auto* v = Setting(key); return v ? *v == "1" || *v == "true" : fallback; };
	a.GetInt = [](OptiPlugin*, const char* key, int32_t fallback) { const auto* v = Setting(key); return v ? static_cast<int32_t>(std::atoi(v->c_str())) : fallback; };
	a.GetFloat = [](OptiPlugin*, const char* key, float fallback) { const auto* v = Setting(key); return v ? static_cast<float>(std::atof(v->c_str())) : fallback; };
	a.GetString = [](OptiPlugin*, const char* key, char* out, size_t bytes, const char* fallback) {
		const auto* v = Setting(key);
		if (out && bytes) std::snprintf(out, bytes, "%s", v ? v->c_str() : fallback ? fallback : "");
		return v != nullptr;
	};
	a.SetBool = [](OptiPlugin*, const char* key, bool v) { gPlugin.settings[Lower(key)] = v ? "true" : "false"; };
	a.SetInt = [](OptiPlugin*, const char* key, int32_t v) { gPlugin.settings[Lower(key)] = std::to_string(v); };
	a.SetFloat = [](OptiPlugin*, const char* key, float v) { gPlugin.settings[Lower(key)] = std::to_string(v); };
	a.SetString = [](OptiPlugin*, const char* key, const char* v) { gPlugin.settings[Lower(key)] = v ? v : ""; };
	a.ResetValue = [](OptiPlugin*, const char* key) { gPlugin.settings.erase(Lower(key)); };
	a.SaveSettings = [](OptiPlugin*) { return true; };
	a.Log = [](OptiPlugin*, OptiLogLevel, const char*) {};
	return a;
}

// ---- The mod's clock --------------------------------------------------------------------------------------------------------------------------

// Half a second without a frame is a pause in the game to the mod, and a software renderer can need that long for one. So it gets the game's time:
// 300 ms for each frame, which gets it over the two seconds that it waits here and there, and a little of what really passes, for whoever waits.
class GameTime
{
public:
	static void For(HMODULE mod)
	{
		auto* image = reinterpret_cast<uint8_t*>(mod);
		const auto* headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(image + reinterpret_cast<const IMAGE_DOS_HEADER*>(image)->e_lfanew);
		const auto& imports = headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
		time = began = GetTickCount64();
		for (auto* from = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(image + imports.VirtualAddress); from->Name; ++from)
		{
			const auto* name = reinterpret_cast<const IMAGE_THUNK_DATA*>(image + from->OriginalFirstThunk);
			auto* place = reinterpret_cast<IMAGE_THUNK_DATA*>(image + from->FirstThunk);
			for (; from->OriginalFirstThunk && name->u1.AddressOfData; ++name, ++place)
			{
				if (IMAGE_SNAP_BY_ORDINAL(name->u1.Ordinal) ||
				    std::strcmp(reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(image + name->u1.AddressOfData)->Name, "GetTickCount64") != 0)
					continue;
				DWORD before = 0u;
				VirtualProtect(place, sizeof(*place), PAGE_READWRITE, &before);
				place->u1.Function = reinterpret_cast<ULONGLONG>(&Now);
				VirtualProtect(place, sizeof(*place), before, &before);
				++places;
			}
		}
	}
	static void Frame()
	{
		AcquireSRWLockExclusive(&lock);
		const ULONGLONG real = GetTickCount64();
		time += 300u + (real - began) / 16u;
		began = real;
		ReleaseSRWLockExclusive(&lock);
	}
	static inline int places = 0;

private:
	static ULONGLONG WINAPI Now()
	{
		AcquireSRWLockShared(&lock);
		const ULONGLONG now = time + (GetTickCount64() - began) / 16u;
		ReleaseSRWLockShared(&lock);
		return now;
	}
	static inline SRWLOCK lock = SRWLOCK_INIT;
	static inline ULONGLONG time = 0u, began = 0u;
};

// ---- DLSS-G's parameters, as the standalone's (GeneratorXeFg.cpp) ---------------------------------------------------------------------------

class Parameters final : public NGXParameter
{
public:
	void Set(const char* n, unsigned long long v) override { Number(n, static_cast<double>(v), v); }
	void Set(const char* n, float v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, double v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, unsigned int v) override { Number(n, v, v); }
	void Set(const char* n, int v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, ID3D11Resource* v) override { values[n] = { 0.0, 0u, v, true }; }
	void Set(const char* n, ID3D12Resource* v) override { values[n] = { 0.0, 0u, v, true }; }
	void Set(const char* n, void* v) override { values[n] = { 0.0, 0u, v, true }; }
	NGXResult Get(const char* n, unsigned long long* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, float* v) const override { return Real(n, v); }
	NGXResult Get(const char* n, double* v) const override { return Real(n, v); }
	NGXResult Get(const char* n, unsigned int* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, int* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, ID3D11Resource** v) const override { return Object(n, v); }
	NGXResult Get(const char* n, ID3D12Resource** v) const override { return Object(n, v); }
	NGXResult Get(const char* n, void** v) const override { return Object(n, v); }
	void Reset() override { values.clear(); }

private:
	struct Value
	{
		double real = 0.0;
		unsigned long long whole = 0u;
		void* object = nullptr;
		bool isObject = false;
	};
	void Number(const char* n, double real, unsigned long long whole) { values[n] = { real, whole, nullptr, false }; }
	const Value* Find(const char* n) const { const auto it = values.find(n); return it == values.end() ? nullptr : &it->second; }
	template <class T> NGXResult Whole(const char* n, T* v) const
	{
		const Value* x = Find(n);
		if (!x || x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->whole);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Real(const char* n, T* v) const
	{
		const Value* x = Find(n);
		if (!x || x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->real);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Object(const char* n, T** v) const
	{
		const Value* x = Find(n);
		if (!x || !x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T*>(x->object);
		return NGX_SUCCESS;
	}
	std::unordered_map<std::string, Value> values;
};

// ---- The scene: everything moves by a whole number of pixels a frame, a disc its own way, under an interface that stands still --------------

struct Scene
{
	int W = 640, H = 360;
	double pan[2] = { 12.0, 4.0 }, disc[2] = { -16.0, 4.0 };

	double Radius() const { return H / 6.0; }
	bool InDisc(double x, double y, double t) const
	{
		const double cx = W * 0.82 + disc[0] * t, cy = H * 0.42 + disc[1] * t;
		return (x - cx) * (x - cx) + (y - cy) * (y - cy) < Radius() * Radius();
	}
	void Color(double x, double y, double t, float* rgb) const
	{
		const bool own = InDisc(x, y, t);
		const double u = x - (own ? disc[0] : pan[0]) * t, v = y - (own ? disc[1] : pan[1]) * t;
		const double base = own ? 0.5 : 0.42;
		rgb[0] = static_cast<float>(base + 0.17 * std::sin(u * 0.31 + 0.9 * std::sin(v * 0.11)) + 0.14 * std::sin(u * 0.047 + v * 0.13));
		rgb[1] = static_cast<float>(base + 0.16 * std::sin(u * 0.23 + v * 0.17) + 0.14 * std::cos(u * 0.061 - v * 0.09) + (own ? 0.12 : 0.0));
		rgb[2] = static_cast<float>(base + 0.16 * std::cos(u * 0.19 - v * 0.27) + 0.14 * std::sin(u * 0.071 + v * 0.053) - (own ? 0.12 : 0.0));
	}
	// A panel with lines 1, a translucent one 2, a cross 3, nothing 0
	int Part(int x, int y) const
	{
		if (x >= 24 && x < 24 + W / 5 && y >= 24 && y < 64) return 1;
		if (x >= W - 24 - W / 5 && x < W - 24 && y >= H - 72 && y < H - 24) return 2;
		return (x == W / 2 && std::abs(y - H / 2) < 12) || (y == H / 2 && std::abs(x - W / 2) < 12) ? 3 : 0;
	}
	// How much of the interface there is, and its colour
	float Interface(int x, int y, float* rgb) const
	{
		switch (Part(x, y))
		{
		case 1: rgb[0] = rgb[1] = rgb[2] = y / 3 % 2 && x / 5 % 3 ? 0.95f : 0.05f; return 1.0f;
		case 2: rgb[0] = 0.1f; rgb[1] = 0.15f; rgb[2] = 0.2f; return 0.6f;
		case 3: rgb[0] = rgb[1] = rgb[2] = 1.0f; return 0.9f;
		default: return 0.0f;
		}
	}
};

uint32_t Pack(const float* rgb, bool eight)
{
	uint32_t v = eight ? 0xFF000000u : 0xC0000000u;
	const float most = eight ? 255.0f : 1023.0f;
	for (int i = 0; i < 3; ++i)
		v |= static_cast<uint32_t>(std::lround(std::clamp(rgb[i], 0.0f, 1.0f) * most)) << (i * (eight ? 8 : 10));
	return v;
}
// In levels of 1023, whatever the format is
double Level(uint32_t v, int i, bool eight) { return eight ? ((v >> (i * 8)) & 255u) * (1023.0 / 255.0) : double((v >> (i * 10)) & 1023u); }

std::vector<uint32_t> Picture(const Scene& s, double t, bool eight, bool withInterface)
{
	std::vector<uint32_t> out(size_t(s.W) * s.H);
	for (int y = 0; y < s.H; ++y)
		for (int x = 0; x < s.W; ++x)
		{
			float c[3], ui[3];
			s.Color(x + 0.5, y + 0.5, t, c);
			const float a = withInterface ? s.Interface(x, y, ui) : 0.0f;
			if (a > 0.0f)
				for (int i = 0; i < 3; ++i) c[i] += (ui[i] - c[i]) * a;
			out[size_t(y) * s.W + x] = Pack(c, eight);
		}
	return out;
}

void Check(HRESULT hr, const char* what)
{
	if (SUCCEEDED(hr)) return;
	std::printf("FAIL: %s 0x%08x\n", what, static_cast<unsigned>(hr));
	std::exit(3);
}

// ---- Direct3D -------------------------------------------------------------------------------------------------------------------------------

struct Gpu
{
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12InfoQueue> messages;
	ComPtr<ID3D12Fence> fence;
	uint64_t value = 0u;
	HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	std::vector<ComPtr<ID3D12CommandAllocator>> allocators;
	std::vector<ComPtr<ID3D12GraphicsCommandList>> lists;
	uint32_t used = 0u;
	std::vector<ComPtr<ID3D12Resource>> kept; // until the queue is empty

	void Start(bool listen, bool gpuBased)
	{
		if (listen || gpuBased)
		{
			SetEnvironmentVariableA("XEFG_DEBUG_LAYER", "1"); // its device isn't the runtime's, and the mod leaves such ones alone otherwise
			ComPtr<ID3D12Debug> debug;
			Check(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)), "the debug layer isn't there");
			debug->EnableDebugLayer();
			ComPtr<ID3D12Debug1> debug1;
			if (gpuBased && SUCCEEDED(debug.As(&debug1))) debug1->SetEnableGPUBasedValidation(TRUE);
		}
		ComPtr<IDXGIFactory4> factory;
		Check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
		ComPtr<IDXGIAdapter> warp;
		Check(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)), "EnumWarpAdapter");
		Check(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
		if (SUCCEEDED(device.As(&messages)))
			messages->SetMessageCountLimit(~0ull);
		D3D12_COMMAND_QUEUE_DESC q{ D3D12_COMMAND_LIST_TYPE_DIRECT };
		Check(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
		Check(device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
	}
	ID3D12GraphicsCommandList* List()
	{
		if (used == lists.size())
		{
			allocators.emplace_back();
			lists.emplace_back();
			Check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocators.back())), "CreateCommandAllocator");
			Check(device->CreateCommandList(0u, D3D12_COMMAND_LIST_TYPE_DIRECT, allocators.back().Get(), nullptr, IID_PPV_ARGS(&lists.back())), "CreateCommandList");
			lists.back()->Close();
		}
		Check(allocators[used]->Reset(), "the allocator's Reset");
		Check(lists[used]->Reset(allocators[used].Get(), nullptr), "the list's Reset");
		return lists[used++].Get();
	}
	void Run(ID3D12GraphicsCommandList* list)
	{
		Check(list->Close(), "the list's Close");
		ID3D12CommandList* one[] = { list };
		queue->ExecuteCommandLists(1u, one);
	}
	void Wait()
	{
		Check(queue->Signal(fence.Get(), ++value), "Signal");
		if (fence->GetCompletedValue() < value)
		{
			fence->SetEventOnCompletion(value, event);
			if (WaitForSingleObject(event, 120000u) != WAIT_OBJECT_0)
			{
				std::printf("FAIL: the queue doesn't get done\n");
				std::exit(4);
			}
		}
		Check(device->GetDeviceRemovedReason(), "the device is gone");
		used = 0u;
		kept.clear();
	}
	ComPtr<ID3D12Resource> Texture(uint32_t w, uint32_t h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES at)
	{
		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
		d.Width = w;
		d.Height = h;
		d.DepthOrArraySize = d.MipLevels = 1u;
		d.Format = f;
		d.SampleDesc.Count = 1u;
		d.Flags = flags;
		ComPtr<ID3D12Resource> r;
		Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, at, nullptr, IID_PPV_ARGS(&r)), "a texture");
		return r;
	}
	ComPtr<ID3D12Resource> Buffer(uint64_t bytes, D3D12_HEAP_TYPE type)
	{
		D3D12_HEAP_PROPERTIES heap{ type };
		D3D12_RESOURCE_DESC d{};
		d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		d.Width = bytes;
		d.Height = d.DepthOrArraySize = d.MipLevels = 1u;
		d.SampleDesc.Count = 1u;
		d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		ComPtr<ID3D12Resource> r;
		Check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST,
			nullptr, IID_PPV_ARGS(&r)), "a buffer");
		return r;
	}
	static D3D12_RESOURCE_BARRIER To(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
		return b;
	}
	// into: in COPY_DEST
	void Upload(ID3D12GraphicsCommandList* list, ID3D12Resource* into, const void* data, uint32_t pixel)
	{
		const D3D12_RESOURCE_DESC d = into->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT at{};
		uint64_t bytes = 0u;
		device->GetCopyableFootprints(&d, 0u, 1u, 0u, &at, nullptr, nullptr, &bytes);
		auto from = Buffer(bytes, D3D12_HEAP_TYPE_UPLOAD);
		uint8_t* p = nullptr;
		Check(from->Map(0u, nullptr, reinterpret_cast<void**>(&p)), "Map");
		for (uint32_t y = 0; y < d.Height; ++y)
			std::memcpy(p + size_t(y) * at.Footprint.RowPitch, static_cast<const uint8_t*>(data) + size_t(y) * d.Width * pixel, size_t(d.Width) * pixel);
		from->Unmap(0u, nullptr);
		D3D12_TEXTURE_COPY_LOCATION to{ into, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, source{ from.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		source.PlacedFootprint = at;
		list->CopyTextureRegion(&to, 0u, 0u, 0u, &source, nullptr);
		kept.push_back(std::move(from));
	}
	std::vector<uint32_t> Read(ID3D12Resource* r, D3D12_RESOURCE_STATES state)
	{
		const D3D12_RESOURCE_DESC d = r->GetDesc();
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT at{};
		uint64_t bytes = 0u;
		device->GetCopyableFootprints(&d, 0u, 1u, 0u, &at, nullptr, nullptr, &bytes);
		auto back = Buffer(bytes, D3D12_HEAP_TYPE_READBACK);
		auto* list = List();
		auto b = To(r, state, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->ResourceBarrier(1u, &b);
		D3D12_TEXTURE_COPY_LOCATION from{ r, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX }, to{ back.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		to.PlacedFootprint = at;
		list->CopyTextureRegion(&to, 0u, 0u, 0u, &from, nullptr);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1u, &b);
		Run(list);
		Wait();
		std::vector<uint32_t> out(size_t(d.Width) * d.Height);
		uint8_t* p = nullptr;
		Check(back->Map(0u, nullptr, reinterpret_cast<void**>(&p)), "Map");
		for (uint32_t y = 0; y < d.Height; ++y)
			std::memcpy(&out[size_t(y) * d.Width], p + size_t(y) * at.Footprint.RowPitch, size_t(d.Width) * 4u);
		back->Unmap(0u, nullptr);
		return out;
	}
	// How many errors and warnings of the debug layer there are, and the first of each kind
	uint64_t Complaints()
	{
		uint64_t errors = 0u;
		std::map<int, uint32_t> seen;
		for (uint64_t i = 0; messages && i < messages->GetNumStoredMessages(); ++i)
		{
			size_t bytes = 0u;
			messages->GetMessage(i, nullptr, &bytes);
			std::vector<uint8_t> room(bytes);
			auto* m = reinterpret_cast<D3D12_MESSAGE*>(room.data());
			if (FAILED(messages->GetMessage(i, m, &bytes)) || m->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
			++errors;
			if (seen[m->ID]++ == 0u && seen.size() <= 12u)
				std::printf("  debug layer %d: %.*s\n", static_cast<int>(m->ID), static_cast<int>((std::min)(m->DescriptionByteLength, size_t(600))), m->pDescription);
		}
		for (const auto& [id, n] : seen)
			if (n > 1u) std::printf("  debug layer %d: %u times\n", id, n);
		if (messages) messages->ClearStoredMessages();
		return errors;
	}
};

struct Inputs
{
	ComPtr<ID3D12Resource> picture, hudless, motion, depth;
};

// Whether the mod's menu has it now
bool MenuSays(const std::string& text)
{
	gPlugin.shown.clear();
	gPlugin.beside = false;
	if (gPlugin.draw) gPlugin.draw(gPlugin.user);
	return std::any_of(gPlugin.shown.begin(), gPlugin.shown.end(), [&](const std::string& line) { return line.find(text) != std::string::npos; });
}
} // namespace

#include "swapchain.h"

int main(int argc, char** argv)
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	std::string dll, save, against;
	std::vector<std::string> statuses;
	Scene scene;
	bool full = false, eight = false, normal = false, hudless = false, listen = false, gpuBased = false, menu = false, parts = false, mend = false, flowLike = false, look = false, camera = false;
	uint32_t frames = 1u, settle = 60u;
	double atMostLevels = -1.0, atMostPercent = 0.0, better[3] = { -1.0, -1.0, -1.0 };
	// As the standalone: there's no swap chain here. The version says that HudTierMode has the meaning of today's menu
	gPlugin.settings = { { "overlap", "0" }, { "vulkanhooks", "false" }, { "xefghostmode", "1" }, { "hudtiermodeversion", "2" } };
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
		else if (a == "-motion") full = std::string(next()) == "full";
		else if (a == "-bits") eight = std::string(next()) == "8";
		else if (a == "-depth") normal = std::string(next()) == "normal";
		else if (a == "-frames") frames = static_cast<uint32_t>(std::clamp(std::atoi(next()), 1, 3));
		else if (a == "-hudless") hudless = true;
		else if (a == "-settle") settle = static_cast<uint32_t>(std::atoi(next()));
		else if (a == "-save") save = next();
		else if (a == "-against") against = next();
		else if (a == "-atmost") { atMostLevels = std::atof(next()); atMostPercent = std::atof(next()); }
		else if (a == "-better") std::sscanf(next(), "%lf,%lf,%lf", &better[0], &better[1], &better[2]);
		else if (a == "-status") statuses.push_back(next());
		else if (a == "-menu") menu = true;
		else if (a == "-parts") parts = true;
		else if (a == "-mend") parts = mend = true;
		else if (a == "-flow") flowLike = true;
		else if (a == "-pan") std::sscanf(next(), "%lf,%lf", &scene.pan[0], &scene.pan[1]);
		else if (a == "-debug") listen = true;
		else if (a == "-gbv") gpuBased = true;
		else if (a == "-look") { look = true; gPlugin.settings["xefghostmode"] = "0"; }
		else if (a == "-camera") camera = true;
		else if (a[0] == '-') { std::printf("FAIL: %s?\n", a.c_str()); return 2; }
		else dll = a;
	}

	Gpu gpu;
	gpu.Start(listen, gpuBased);
	const HMODULE mod = LoadLibraryExA(dll.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
	if (!mod) { std::printf("FAIL: %s: error %lu\n", dll.c_str(), GetLastError()); return 3; }
	const auto init = reinterpret_cast<PFN_OptiPluginInit>(GetProcAddress(mod, OPTI_PLUGIN_INIT_NAME));
	const auto create = reinterpret_cast<NGXResult (*)(ID3D12GraphicsCommandList*, uint32_t, NGXParameter*, NGXHandle**)>(GetProcAddress(mod, "NVSDK_NGX_D3D12_CreateFeature"));
	const auto evaluate = reinterpret_cast<NGXResult (*)(ID3D12GraphicsCommandList*, const NGXHandle*, NGXParameter*, void*)>(GetProcAddress(mod, "NVSDK_NGX_D3D12_EvaluateFeature"));
	const auto release = reinterpret_cast<NGXResult (*)(NGXHandle*)>(GetProcAddress(mod, "NVSDK_NGX_D3D12_ReleaseFeature"));
	if (!init || !create || !evaluate || !release) { std::printf("FAIL: the dll's exports\n"); return 3; }
	if (!look) GameTime::For(mod);
	if (!look && !GameTime::places) { std::printf("FAIL: the dll has no GetTickCount64\n"); return 3; }
	const OptiPluginApi api = MakeApi();
	if (!init(&api, &gPlugin)) { std::printf("FAIL: OptiPluginInit\n"); return 3; }
	if (look)
		return swapchain::Look(gpu, dll.substr(0u, dll.find_last_of("\\/") + 1u), static_cast<uint32_t>(scene.W), static_cast<uint32_t>(scene.H), frames, eight, hudless, camera,
			api.GetBool(&gPlugin, "HostFrameWarp", false));

	const uint32_t W = static_cast<uint32_t>(scene.W), H = static_cast<uint32_t>(scene.H), mW = full ? W : (W + 1u) / 2u, mH = full ? H : (H + 1u) / 2u;
	const DXGI_FORMAT format = eight ? DXGI_FORMAT_R8G8B8A8_UNORM : DXGI_FORMAT_R10G10B10A2_UNORM;
	Parameters params;
	params.Set("Width", W);
	params.Set("Height", H);
	NGXHandle* feature = nullptr;
	{
		auto* list = gpu.List();
		const NGXResult r = create(list, NGX_FEATURE_FRAME_GENERATION, &params, &feature);
		gpu.Run(list);
		gpu.Wait();
		if (r != NGX_SUCCESS || !feature) { std::printf("FAIL: CreateFeature 0x%08x\n", r); return 3; }
	}

	Inputs in[3];
	for (Inputs& f : in)
	{
		f.picture = gpu.Texture(W, H, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		f.hudless = gpu.Texture(W, H, format, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST);
		f.motion = gpu.Texture(mW, mH, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
		f.depth = gpu.Texture(mW, mH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
	}
	std::vector<ComPtr<ID3D12Resource>> outputs(frames);
	for (auto& o : outputs) o = gpu.Texture(W, H, format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

	const auto half = [](float f) { // -2048 .. 2048 in steps that a pixel's motion has
		uint32_t b;
		std::memcpy(&b, &f, 4u);
		const uint32_t e = (b >> 23) & 255u;
		return static_cast<uint16_t>(e < 113u ? (b >> 16) & 0x8000u : ((b >> 16) & 0x8000u) | ((e - 112u) << 10) | ((b >> 13) & 1023u));
	};
	// One of the game's frames at t, and the generated ones to the one before
	uint32_t ring = 0u, failures = 0u;
	const auto show = [&](double t, bool restart) {
		GameTime::Frame();
		Inputs& f = in[ring++ % 3u];
		auto* list = gpu.List();
		auto b = Gpu::To(f.picture.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
		list->ResourceBarrier(1u, &b);
		gpu.Upload(list, f.picture.Get(), Picture(scene, t, eight, true).data(), 4u);
		if (hudless) gpu.Upload(list, f.hudless.Get(), Picture(scene, t, eight, false).data(), 4u);
		std::vector<uint16_t> motion(size_t(mW) * mH * 2u);
		std::vector<float> depth(size_t(mW) * mH);
		for (uint32_t y = 0; y < mH; ++y)
			for (uint32_t x = 0; x < mW; ++x)
			{
				const size_t i = size_t(y) * mW + x;
				const bool own = scene.InDisc((x + 0.5) * W / mW, (y + 0.5) * H / mH, t);
				for (int k = 0; k < 2; ++k) motion[i * 2u + k] = half(static_cast<float>(-(own ? scene.disc : scene.pan)[k]));
				depth[i] = own != normal ? 0.6f : 0.2f;
			}
		gpu.Upload(list, f.motion.Get(), motion.data(), 4u);
		gpu.Upload(list, f.depth.Get(), depth.data(), 4u);
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		list->ResourceBarrier(1u, &b);
		gpu.Run(list);

		params.Reset();
		params.Set("DLSSG.Backbuffer", f.picture.Get());
		params.Set("DLSSG.MVecs", f.motion.Get());
		params.Set("DLSSG.Depth", f.depth.Get());
		if (hudless) params.Set("DLSSG.HUDLess", f.hudless.Get());
		params.Set("DLSSG.MvecScaleX", static_cast<float>(mW) / static_cast<float>(W));
		params.Set("DLSSG.MvecScaleY", static_cast<float>(mH) / static_cast<float>(H));
		params.Set("DLSSG.DepthInverted", normal ? 0u : 1u);
		params.Set("DLSSG.CameraMotionIncluded", 1u);
		params.Set("DLSSG.EnableInterp", 1u);
		params.Set("DLSSG.Reset", restart ? 1u : 0u);
		params.Set("DLSSG.MultiFrameCount", frames);
		params.Set("DLSSG.CameraNear", 0.1f);
		params.Set("DLSSG.CameraFar", 1000.0f);
		params.Set("DLSSG.CameraFOV", 1.0f);
		params.Set("DLSSG.CameraAspectRatio", static_cast<float>(W) / static_cast<float>(H));
		const char* const axes[4] = { "Pos", "Up", "Right", "Fwd" };
		const float vectors[4][3] = { { 0, 0, 0 }, { 0, 1, 0 }, { 1, 0, 0 }, { 0, 0, 1 } };
		for (int a = 0; a < 4; ++a)
			for (int c = 0; c < 3; ++c)
				params.Set((std::string("DLSSG.Camera") + axes[a] + "XYZ"[c]).c_str(), vectors[a][c]);
		for (uint32_t i = 1u; i <= frames; ++i)
		{
			params.Set("DLSSG.MultiFrameIndex", i);
			params.Set("DLSSG.OutputInterpolated", outputs[i - 1u].Get());
			list = gpu.List();
			const NGXResult r = evaluate(list, feature, &params, nullptr);
			if (r != NGX_SUCCESS && failures++ < 4u) std::printf("  EvaluateFeature 0x%08x\n", r);
			gpu.Run(list);
		}
		gpu.Wait();
	};

	// Until the menu says what it should, and it has seen something of the game
	constexpr double kRound = 16.0;
	const ULONGLONG began = GetTickCount64();
	uint32_t shown = 0u;
	const auto settled = [&] { return std::all_of(statuses.begin(), statuses.end(), MenuSays); };
	for (; shown < 12u || (GetTickCount64() - began < settle * 1000u && !settled()); ++shown)
		show(std::fmod(shown, kRound), shown % static_cast<uint32_t>(kRound) == 0u);

	// The part that is looked at
	constexpr uint32_t kBefore = 10u, kPairs = 8u;
	std::vector<uint32_t> all;
	double away[3]{}, count[3]{}; // everywhere, near the interface, around the disc
	xemfg_standalone::Edges edges;
	if (mend && !edges.Prepare(gpu.device.Get(), W, H, mW, mH, format)) { std::printf("FAIL: the edge pass 0x%08x\n", static_cast<unsigned>(edges.Failed())); return 3; }
	double mended[4][4]{};
	double edge[4][4][2]{};       // [left, right, top, bottom][how far from it: 0, 4, 8, 16 to 32 pixels][the sum, the count]
	double part[4][2][5]{};       // [a part of the interface][in it, beside it][the count, from the real picture, from the others below]
	// How far the frame is from the scene's other moments, by some of its pixels: the nearest one says which moment it shows
	constexpr int kMoments = 25;
	std::vector<std::array<double, kMoments>> moments(frames);
	for (uint32_t k = 0; k <= kBefore + kPairs; ++k)
	{
		show(k, k == 0u);
		Inputs& newest = in[(ring - 1u) % 3u];
		const auto keep = [&] { if (!mend) return; auto* list = gpu.List(); edges.Keep(list, newest.picture.Get()); gpu.Run(list); gpu.Wait(); };
		if (k <= kBefore) { keep(); continue; }
		for (uint32_t i = 0; i < frames; ++i)
		{
			const double t = k - 1.0 + (i + 1.0) / (frames + 1.0);
			const auto got = gpu.Read(outputs[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			const auto real = Picture(scene, t, eight, true);
			std::vector<uint32_t> better2;
			if (mend)
			{
				auto* list = gpu.List();
				edges.Mend(list, i, newest.picture.Get(), newest.motion.Get(), outputs[i].Get(), (i + 1.0f) / (frames + 1.0f), flowLike);
				gpu.Run(list);
				gpu.Wait();
				better2 = gpu.Read(outputs[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
			}
			std::vector<uint32_t> bare, next, bareNext;
			if (parts)
			{
				bare = Picture(scene, t, eight, false);
				next = Picture(scene, k, eight, true);
				bareNext = Picture(scene, k, eight, false);
			}
			all.insert(all.end(), got.begin(), got.end());
			for (int m = 0; m < kMoments; ++m)
				for (int y = 3; y < scene.H; y += 11)
					for (int x = 5; x < scene.W; x += 13)
					{
						float c[3], ignored[3];
						if (scene.Interface(x, y, ignored) > 0.0f) continue;
						scene.Color(x + 0.5, y + 0.5, t + (m - kMoments / 2) / 8.0, c);
						const uint32_t there = Pack(c, eight);
						for (int j = 0; j < 3; ++j) moments[i][m] += std::abs(Level(got[size_t(y) * W + x], j, eight) - Level(there, j, eight));
					}
			for (int y = 0; y < scene.H; ++y)
				for (int x = 0; x < scene.W; ++x)
				{
					const size_t p = size_t(y) * W + x;
					double d = 0.0, after = 0.0;
					for (int c = 0; mend && c < 3; ++c) after += std::abs(Level(better2[p], c, eight) - Level(real[p], c, eight)) / 3.0;
					for (int c = 0; c < 3; ++c) d += std::abs(Level(got[p], c, eight) - Level(real[p], c, eight)) / 3.0;
					bool nearUi = false;
					float ignored[3];
					for (int o = -16; o <= 16 && !nearUi; o += 4) nearUi = x + o >= 0 && x + o < scene.W && scene.Interface(x + o, y, ignored) > 0.0f;
					const bool around = scene.InDisc(x, y, t - 1.0) || scene.InDisc(x, y, t) || scene.InDisc(x, y, t + 1.0);
					away[0] += d; count[0] += 1.0;
					if (nearUi) { away[1] += d; count[1] += 1.0; }
					if (around && !nearUi) { away[2] += d; count[2] += 1.0; }
					if (!parts) continue;
					if (!nearUi && !around)
					{
						const int to[4] = { x, scene.W - 1 - x, y, scene.H - 1 - y };
						for (int e = 0; e < 4; ++e)
							if (to[e] < 32) { const int b = to[e] < 4 ? 0 : to[e] < 8 ? 1 : to[e] < 16 ? 2 : 3; double* v = edge[e][b]; v[0] += d; v[1] += 1.0; mended[e][b] += after; }
					}
					int of = scene.Part(x, y);
					const bool beside = of == 0;
					for (int o = 1; o <= 16 && of == 0; ++o)
						for (const auto& [ox, oy] : { std::pair{ o, 0 }, { -o, 0 }, { 0, o }, { 0, -o } })
							if (of == 0) of = scene.Part(x + ox, y + oy);
					if (of == 0) continue;
					double from[3]{}; // the scene without the interface; the next real frame; the scene and what the interface adds to the next one
					for (int c = 0; c < 3; ++c)
					{
						const double v = Level(got[p], c, eight), n = Level(next[p], c, eight), b = Level(bare[p], c, eight);
						from[0] += std::abs(v - b) / 3.0;
						from[1] += std::abs(v - n) / 3.0;
						from[2] += std::abs(v - (b + n - Level(bareNext[p], c, eight))) / 3.0;
					}
					double* to = part[of][beside];
					to[0] += 1.0;
					to[1] += d;
					for (int i2 = 0; i2 < 3; ++i2) to[2 + i2] += from[i2];
				}
		}
		keep();
	}
	for (int i = 0; i < 3; ++i) away[i] /= (std::max)(count[i], 1.0);
	bool ok = failures == 0u;
	std::printf("from the real picture: %.2f of 1023 everywhere, %.2f near the interface, %.2f around the disc (%u game frames to settle)\n", away[0], away[1], away[2], shown);

	for (int e = 0; parts && e < 4; ++e)
	{
		static const char* const names[] = { "left", "right", "top", "bottom" };
		std::printf("  at the %s edge, 0, 4, 8 and 16 to 32 pixels from it: %.1f %.1f %.1f %.1f\n", names[e], edge[e][0][0] / edge[e][0][1], edge[e][1][0] / edge[e][1][1],
			edge[e][2][0] / edge[e][2][1], edge[e][3][0] / edge[e][3][1]);
		if (mend) std::printf("  %*s with the edge pass: %.1f %.1f %.1f %.1f\n", 39, "", mended[e][0] / edge[e][0][1], mended[e][1] / edge[e][1][1], mended[e][2] / edge[e][2][1], mended[e][3] / edge[e][3][1]);
	}
	if (parts)
		for (int of = 1; of < 4; ++of)
			for (int beside = 0; beside < 2; ++beside)
			{
				const double* v = part[of][beside];
				const double n = (std::max)(v[0], 1.0);
				std::printf("  %s %-17s: %6.2f from the real picture, %6.2f from the scene without it, %6.2f from the next real frame, %6.2f from the scene and what the next frame's adds\n",
					beside ? "beside" : "in    ", of == 1 ? "the panel" : of == 2 ? "the translucent one" : "the cross", v[1] / n, v[2] / n, v[3] / n, v[4] / n);
			}

	for (uint32_t i = 0; i < frames; ++i)
	{
		const int nearest = static_cast<int>(std::min_element(moments[i].begin(), moments[i].end()) - moments[i].begin()) - kMoments / 2;
		if (nearest == 0) continue;
		std::printf("FAIL: frame %u of %u shows the scene %+.3f of a game frame from its time\n", i + 1u, frames, nearest / 8.0);
		ok = false;
	}

	if (!save.empty())
	{
		std::FILE* f = nullptr;
		if (fopen_s(&f, save.c_str(), "wb") == 0 && f)
		{
			std::fwrite(all.data(), 4u, all.size(), f);
			std::fclose(f);
		}
	}
	if (!against.empty())
	{
		std::vector<uint32_t> other(all.size());
		std::FILE* f = nullptr;
		if (fopen_s(&f, against.c_str(), "rb") != 0 || !f || std::fread(other.data(), 4u, other.size(), f) != other.size())
		{
			std::printf("FAIL: %s isn't there or of another size\n", against.c_str());
			ok = false;
		}
		else
		{
			double most = 0.0;
			uint64_t different = 0u, two = 0u;
			const double level = eight ? 1023.0 / 255.0 : 1.0;
			for (size_t p = 0; p < all.size(); ++p)
			{
				double d = 0.0;
				for (int c = 0; c < 3; ++c) d = (std::max)(d, std::abs(Level(all[p], c, eight) - Level(other[p], c, eight)) / level);
				most = (std::max)(most, d);
				different += d > 0.5;
				two += d > 1.5;
			}
			const double percent = 100.0 * double(two) / double(all.size());
			std::printf("against %s: at most %.0f levels, %.3f %% of the pixels differ, %.4f %% by two or more\n", against.c_str(), most, 100.0 * double(different) / double(all.size()), percent);
			if (atMostLevels >= 0.0 && (most > atMostLevels || percent > atMostPercent)) ok = false;
		}
		if (f) std::fclose(f);
	}
	for (int i = 0; i < 3; ++i)
		if (better[i] >= 0.0 && away[i] > better[i])
		{
			std::printf("FAIL: %.2f away %s, more than %.2f\n", away[i], i == 0 ? "everywhere" : i == 1 ? "near the interface" : "around the disc", better[i]);
			ok = false;
		}

	(void)MenuSays("");
	for (const std::string& s : statuses)
	{
		const bool there = MenuSays(s);
		std::printf("the menu %s \"%s\"\n", there ? "says" : "doesn't say", s.c_str());
		ok = ok && there;
	}
	const uint64_t complaints = gpu.Complaints();
	ok = ok && complaints == 0u;
	if (listen || gpuBased) std::printf("debug layer errors: %llu\n", static_cast<unsigned long long>(complaints));
	if (!ok || menu)
		for (const std::string& line : gPlugin.shown) std::printf("  menu: %s\n", line.c_str());

	release(feature);
	gpu.Wait();
	std::printf("%s\n", ok ? "OK" : "FAIL");
	std::fflush(stdout);
	TerminateProcess(GetCurrentProcess(), ok ? 0u : 1u); // the mod's threads may still be at it
	return 1;
}
