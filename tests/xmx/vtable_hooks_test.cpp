// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/VtableHooks.h. First with objects of its own, each with a vtable of its own, as every command list has from Direct3D 12's 1.619 on. Then with
// command lists on WARP, of the Direct3D 12 that is there: with D3D12Core.dll of an Agility SDK in the folder D3D12 beside this program, of that one.
#include "../../src/VtableHooks.h"

#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdio>
#include <memory>
#include <set>
#include <string>
#include <vector>

#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "dxgi.lib")

#ifdef AGILITY
extern "C"
{
__declspec(dllexport) extern const UINT D3D12SDKVersion = AGILITY;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
#endif

namespace Log
{
void Write(std::string_view level, std::string_view message) { std::printf("  [%.*s] %.*s\n", int(level.size()), level.data(), int(message.size()), message.data()); }
bool IsEnabled() noexcept { return true; }
} // namespace Log

namespace
{
using Microsoft::WRL::ComPtr;

int failed = 0;
void Check(const char* what, bool ok, const std::string& how = {})
{
	std::printf("%-88s %s%s%s\n", what, ok ? "passed" : "FAILED", how.empty() ? "" : ": ", how.c_str());
	failed += !ok;
}

struct Object
{
	void** vtable;
};
using Method = int (*)(Object*);

VtableHooks::Classes<2> classes;
int seen = 0, others = 0;

template <size_t Slot> int Plain(Object*) { return static_cast<int>(Slot); }
template <size_t... Slots> void Fill(void** to, std::index_sequence<Slots...>) { ((to[Slots] = reinterpret_cast<void*>(&Plain<Slots>)), ...); }

constexpr size_t First = 5, Second = 9;
int HookFirst(Object* o)
{
	++seen;
	return reinterpret_cast<Method>(classes.Original(o, 0))(o);
}
int HookSecond(Object* o)
{
	++seen;
	return reinterpret_cast<Method>(classes.Original(o, 1))(o);
}
void* another; // what another mod found in the vtable
int Another(Object* o)
{
	++others;
	return reinterpret_cast<Method>(another)(o);
}
bool Hook(Object& o)
{
	static const VtableHooks::Classes<2>::Hooks hooks{ { First, reinterpret_cast<void*>(&HookFirst) }, { Second, reinterpret_cast<void*>(&HookSecond) } };
	return classes.Hook(&o, hooks);
}
// Both hooked methods and one beside them, each once
bool Right(Object& o, int hooked)
{
	seen = 0;
	const bool same = reinterpret_cast<Method>(o.vtable[First])(&o) == static_cast<int>(First) && reinterpret_cast<Method>(o.vtable[Second])(&o) == static_cast<int>(Second) &&
		reinterpret_cast<Method>(o.vtable[Second + 1])(&o) == static_cast<int>(Second + 1);
	return same && seen == hooked;
}

void Objects()
{
	constexpr size_t Many = VtableHooks::Classes<2>::Max;
	std::vector<std::unique_ptr<void*[]>> vtables;
	std::vector<Object> all;
	for (size_t i = 0; i <= Many; ++i)
	{
		vtables.push_back(std::make_unique<void*[]>(VtableHooks::Methods));
		Fill(vtables.back().get(), std::make_index_sequence<VtableHooks::Methods>{});
		all.push_back({ vtables.back().get() });
	}
	size_t hooked = 0, right = 0;
	for (size_t i = 0; i < Many; ++i)
		hooked += Hook(all[i]);
	for (size_t i = 0; i < Many; ++i)
		right += Right(all[i], 2);
	Check("each object has a vtable of its own", hooked == Many && right == Many, std::to_string(hooked) + " hooked, " + std::to_string(right) + " right, of " + std::to_string(Many));
	Check("one more than there is room for is said, and left as it was", !Hook(all[Many]) && Right(all[Many], 0));

	Fill(all[3].vtable, std::make_index_sequence<VtableHooks::Methods>{});
	const bool gone = Right(all[3], 0);
	Check("a vtable that came back at the same place without the hooks gets them again", gone && Hook(all[3]) && Right(all[3], 2));

	another = all[4].vtable[First];
	all[4].vtable[First] = reinterpret_cast<void*>(&Another);
	others = 0;
	Check("another mod's hook over it stays", Hook(all[4]) && all[4].vtable[First] == reinterpret_cast<void*>(&Another) && Right(all[4], 2) && others == 1, std::to_string(others));
}

VtableHooks::Classes<1> lists;
constexpr size_t SlotBarrier = 26; // ID3D12GraphicsCommandList::ResourceBarrier
int barriers = 0;
void STDMETHODCALLTYPE HookBarrier(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* b)
{
	++barriers;
	reinterpret_cast<decltype(&HookBarrier)>(lists.Original(list, 0))(list, count, b);
}

void Lists()
{
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter> warp;
	ComPtr<ID3D12Device> device;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) ||
		FAILED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
		return Check("a device on WARP", false);
	wchar_t core[MAX_PATH]{};
	GetModuleFileNameW(GetModuleHandleW(L"D3D12Core.dll"), core, MAX_PATH);
	std::printf("Direct3D 12: %ls\n", core);
#ifdef AGILITY
	Check("it is the one beside this program", std::wstring(core).find(L"\\D3D12\\D3D12Core.dll") != std::wstring::npos);
#endif
	static const VtableHooks::Classes<1>::Hooks hooks{ { SlotBarrier, reinterpret_cast<void*>(&HookBarrier) } };
	const auto make = [&](ComPtr<ID3D12CommandAllocator>& allocator, ComPtr<ID3D12GraphicsCommandList>& list)
	{
		return SUCCEEDED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) &&
			SUCCEEDED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
	};
	const auto barrier = [](ID3D12GraphicsCommandList* list)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		const int before = barriers;
		list->ResourceBarrier(1, &b);
		return barriers == before + 1;
	};
	constexpr int Kept = 40, Turns = 200;
	std::set<void**> vtables;
	int good = 0;
	{
		std::vector<ComPtr<ID3D12CommandAllocator>> allocators(Kept);
		std::vector<ComPtr<ID3D12GraphicsCommandList>> all(Kept);
		for (int i = 0; i < Kept; ++i)
			if (make(allocators[i], all[i]) && lists.Hook(all[i].Get(), hooks))
				vtables.insert(*reinterpret_cast<void***>(all[i].Get()));
		for (const auto& list : all)
			good += list && barrier(list.Get()) && SUCCEEDED(list->Close());
	}
	Check("40 command lists at a time", good == Kept, std::to_string(good) + ", with " + std::to_string(vtables.size()) + " vtables");
	// Made and gone, as a game's do when its window changes
	good = 0;
	for (int i = 0; i < Turns; ++i)
	{
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
		if (!make(allocator, list))
			continue;
		vtables.insert(*reinterpret_cast<void***>(list.Get())); // a closed one has another, which all of them share
		good += lists.Hook(list.Get(), hooks) && barrier(list.Get()) && SUCCEEDED(list->Close());
	}
	Check("200 more, one after the other", good == Turns, std::to_string(good) + ", " + std::to_string(vtables.size()) + " vtables in all, " + std::to_string(lists.Size()) + " kept");
}
} // namespace

int main()
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	Objects();
	Lists();
	std::printf("== %d failed\n", failed);
	return failed ? 1 : 0;
}
