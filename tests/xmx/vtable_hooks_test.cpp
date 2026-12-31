// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/VtableHooks.h. First with objects of its own, each with a vtable of its own, as every command list has from Direct3D 12's 1.619 on. Then with
// command lists on WARP, of the Direct3D 12 that is there: with D3D12Core.dll of an Agility SDK in the folder D3D12 beside this program, of that one. And
// what a window that changes its size over and over does to the tables that cuda_route.cpp keeps (src/MfgPort/Cuda/ListTables.h)
#include "../../src/VtableHooks.h"
#include "../../src/MfgPort/Cuda/ListTables.h"

#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdio>
#include <memory>
#include <random>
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
// The same of another type of list, as a compute list has them where the driver tells it from a direct one
template <size_t Slot> int Compute(Object*) { return 100 + static_cast<int>(Slot); }
template <size_t... Slots> void Fill(void** to, std::index_sequence<Slots...>) { ((to[Slots] = reinterpret_cast<void*>(&Plain<Slots>)), ...); }
template <size_t... Slots> bool IsPlain(void* method, std::index_sequence<Slots...>)
{
	return ((method == reinterpret_cast<void*>(&Plain<Slots>) || method == reinterpret_cast<void*>(&Compute<Slots>)) || ...);
}
bool Genuine(void* method) { return IsPlain(method, std::make_index_sequence<VtableHooks::Methods>{}); }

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
bool Right(Object& o, int hooked, int more = 0)
{
	seen = 0;
	const bool same = reinterpret_cast<Method>(o.vtable[First])(&o) == static_cast<int>(First) + more && reinterpret_cast<Method>(o.vtable[Second])(&o) == static_cast<int>(Second) + more &&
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

	const auto compute = [](void** vtable) { vtable[First] = reinterpret_cast<void*>(&Compute<First>), vtable[Second] = reinterpret_cast<void*>(&Compute<Second>); };
	Fill(all[5].vtable, std::make_index_sequence<VtableHooks::Methods>{});
	compute(all[5].vtable);
	Check("a vtable that came back with a compute list's methods: the hooks run, and those methods behind them", Hook(all[5]) && Right(all[5], 2, 100));
	Fill(all[5].vtable, std::make_index_sequence<VtableHooks::Methods>{});
	Check("and with a direct list's again", Hook(all[5]) && Right(all[5], 2));
}

// As Direct3D 12's lists: the vtable is a part of the object
struct List : Object
{
	void* methods[VtableHooks::Methods];
	List() { New(); }
	void New() { vtable = methods, Fill(methods, std::make_index_sequence<VtableHooks::Methods>{}); }
};
VtableHooks::Classes<2> newer;
int HookFirstOfNewer(Object* o)
{
	++seen;
	return reinterpret_cast<Method>(newer.Original(o, 0))(o);
}
int HookSecondOfNewer(Object* o)
{
	++seen;
	return reinterpret_cast<Method>(newer.Original(o, 1))(o);
}

void ListsOfTwoTypes()
{
	static const VtableHooks::Classes<2>::Hooks hooks{ { First, reinterpret_cast<void*>(&HookFirstOfNewer) }, { Second, reinterpret_cast<void*>(&HookSecondOfNewer) } };
	const auto direct = std::make_unique<List>(), compute = std::make_unique<List>(), one = std::make_unique<List>();
	compute->vtable[First] = reinterpret_cast<void*>(&Compute<First>);
	compute->vtable[Second] = reinterpret_cast<void*>(&Compute<Second>);
	Check("a compute list after a direct one, at another address: each has its own methods behind the hooks",
		newer.Hook(direct.get(), hooks) && newer.Hook(compute.get(), hooks) && Right(*direct, 2) && Right(*compute, 2, 100));
	one->vtable[First] = reinterpret_cast<void*>(&Compute<First>);
	Check("one method is another one, the rest is as before", newer.Hook(one.get(), hooks) && (seen = 0, reinterpret_cast<Method>(one->vtable[First])(one.get())) == 100 + int(First) &&
		reinterpret_cast<Method>(one->vtable[Second])(one.get()) == int(Second) && seen == 2);

	// A new list in which another mod already has a hook: it can be that this one calls the dll's hook, which it found in a list before
	direct->New();
	another = reinterpret_cast<void*>(&Plain<First>);
	direct->vtable[First] = reinterpret_cast<void*>(&Another);
	Check("another mod's hook in a new list: said, and the list left as it was", !newer.Hook(direct.get(), hooks) && Right(*direct, 0));
	const auto other = std::make_unique<List>();
	other->vtable[First] = reinterpret_cast<void*>(&Another);
	Check("the same at another address", !newer.Hook(other.get(), hooks) && Right(*other, 0));
	direct->New();
	Check("and the hooks are back once there is none", newer.Hook(direct.get(), hooks) && Right(*direct, 2));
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

	// A list of each type at the same time, and one after the other, so that one gets the other's address
	const auto makeOf = [&](D3D12_COMMAND_LIST_TYPE type, ComPtr<ID3D12CommandAllocator>& allocator, ComPtr<ID3D12GraphicsCommandList>& list)
	{
		return SUCCEEDED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocator))) &&
			SUCCEEDED(device->CreateCommandList(0, type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)));
	};
	good = 0;
	size_t differ = 0;
	for (int i = 0; i < Kept; ++i)
	{
		ComPtr<ID3D12CommandAllocator> allocators[2];
		ComPtr<ID3D12GraphicsCommandList> two[2];
		if (!makeOf(i % 2 ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0], two[0]) ||
			!makeOf(i % 2 ? D3D12_COMMAND_LIST_TYPE_DIRECT : D3D12_COMMAND_LIST_TYPE_COMPUTE, allocators[1], two[1]))
			continue;
		if (i == 0)
			for (size_t m = 0; m < VtableHooks::Methods; ++m)
				differ += (*reinterpret_cast<void***>(two[0].Get()))[m] != (*reinterpret_cast<void***>(two[1].Get()))[m];
		bool both = true;
		for (const auto& list : two)
			both = both && lists.Hook(list.Get(), hooks) && barrier(list.Get()) && SUCCEEDED(list->Close());
		good += both;
	}
	Check("a direct and a compute list, 40 times", good == Kept, std::to_string(good) + ", " + std::to_string(differ) + " methods that are others on this driver");
	Check("Direct3D's methods are known as such", VtableHooks::OfDirect3D((*reinterpret_cast<void***>(device.Get()))[11]) && !VtableHooks::OfDirect3D(reinterpret_cast<void*>(&HookBarrier)));
}

// Twelve command lists for each size of the window, the ones before go when the new ones are there or before that, and textures and other memory of
// other sizes come between. As cuda_route.cpp has it: it holds each list until nobody else does, and looks for those before it takes a new one
void Resized()
{
	struct Cell
	{
		std::atomic<void**> table{};
		bool gone{};
		ID3D12GraphicsCommandList* list{};
	};
	static xefg_cuda::ListTables<Cell, 256> tables;
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter> warp;
	ComPtr<ID3D12Device> device;
	if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) ||
		FAILED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
		return Check("a device on WARP", false);
	struct List12
	{
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
	};
	constexpr int Sizes = 300, Each = 12;
	std::mt19937 random(1);
	std::set<void**> addresses;
	std::vector<List12> now;
	std::vector<ComPtr<ID3D12Resource>> textures;
	std::vector<std::unique_ptr<char[]>> memory;
	int refused = 0, wrong = 0, made = 0, after128 = 0;
	for (int size = 0; size < Sizes; ++size)
	{
		std::vector<List12> before = std::move(now);
		now.clear();
		if (size % 2)
			before.clear();
		for (auto& block : memory)
			if (random() % 2)
				block.reset();
		std::erase_if(memory, [](const auto& block) { return !block; });
		for (int i = 0; i < 60; ++i)
			memory.push_back(std::make_unique<char[]>(256u + random() % 20000u));
		textures.clear();
		for (int i = 0; i < 6; ++i)
		{
			D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
			D3D12_RESOURCE_DESC d{};
			d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
			d.Width = 64u + random() % 512u, d.Height = 64u + random() % 512u;
			d.DepthOrArraySize = d.MipLevels = 1u;
			d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
			d.SampleDesc.Count = 1u;
			textures.emplace_back();
			device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&textures.back()));
		}
		for (int i = 0; i < Each; ++i)
		{
			List12 l;
			const auto type = i % 3 ? D3D12_COMMAND_LIST_TYPE_DIRECT : D3D12_COMMAND_LIST_TYPE_COMPUTE;
			if (FAILED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&l.allocator))) || FAILED(device->CreateCommandList(0, type, l.allocator.Get(), nullptr, IID_PPV_ARGS(&l.list))))
				continue;
			++made;
			void** const table = *reinterpret_cast<void***>(l.list.Get());
			for (Cell& cell : tables)
				if (cell.list && (cell.list->AddRef(), cell.list->Release()) == 1)
					cell.gone = std::exchange(cell.list, nullptr)->Release() == 0;
			Cell* cell = tables.Find(table);
			// Windows' own lists have one table for all of them, which cuda_route.cpp keeps as a shared one
			if (VtableHooks::HasItsOwn(l.list.Get(), table))
			{
				const bool added = !cell;
				wrong += cell && cell->list; // a list that is still there can't have its table
				if (added && !(cell = tables.Room(table)))
					++refused;
				else
				{
					if (added) tables.Put(*cell, table);
					cell->gone = false;
					(cell->list = l.list.Get())->AddRef();
				}
			}
			after128 += addresses.size() >= 128 && !addresses.contains(table);
			addresses.insert(table);
			l.list->Close();
			now.push_back(std::move(l));
		}
	}
	Check("300 sizes of the window, 12 command lists each: none is refused", !refused && !wrong && made == Sizes * Each,
		std::to_string(addresses.size()) + " vtables, " + std::to_string(tables.Used()) + " cells; with room for 128 and none given back " + std::to_string(after128) + " would have been");
	for (Cell& cell : tables)
		if (cell.list)
			std::exchange(cell.list, nullptr)->Release();
}
} // namespace

int main()
{
	setvbuf(stdout, nullptr, _IONBF, 0);
	VtableHooks::genuine = &Genuine;
	Objects();
	ListsOfTwoTypes();
	VtableHooks::genuine = &VtableHooks::OfDirect3D;
	Lists();
	Resized();
	std::printf("== %d failed\n", failed);
	return failed ? 1 : 0;
}
