#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (src/VtableHooks.h, FakeMichau, GPL-3.0), see NOTICE.md. Here a method is given by its slot.
//
// Hooks on methods of D3D12's classes: the vtable all objects of a class share is patched, once and for good

#include "Util.h"

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <mutex>
#include <string_view>
#include <utility>

namespace VtableHooks
{
	// Of ID3D12Device and the command lists, the methods every version has. Later slots may not be there
	constexpr size_t Methods = 44;

	// A vtable as it was before this dll patched it. Another mod can give an object a copy of one that already has the
	// dll's hooks, and put hooks of its own over some of them
	struct Vtable
	{
		void** address;
		void* methods[Methods];
		bool copy;

		size_t Same(const Vtable& other) const
		{
			size_t same = 0;
			for (size_t i = 0; i < Methods; i++)
				same += methods[i] == other.methods[i];
			return same;
		}
	};

	// What's below is guarded by it: one at a time installs hooks, whatever they're for
	inline std::mutex lock;

	// From Direct3D 12's 1.619 on, every command list has a vtable of its own: as many as a game keeps lists (after the mGPU plugin for OptiScaler, GPL-3.0)
	inline Vtable vtables[512];
	inline size_t vtableCount = 0;
	// Every function of the dll's that was put into one
	inline void* installed[64];
	inline size_t installedCount = 0;

	// Whether a method is Direct3D 12's own or the graphics card's driver's. Such a one never calls a hook of the dll's, as another mod's may, which
	// can have found the hook where it put its own. So it's the original wherever it stands
	inline bool OfDirect3D(void* method)
	{
		static std::pair<void*, bool> told[32]; // guarded by lock, as the rest
		static size_t next = 0;
		if (const auto known = std::find_if(std::begin(told), std::end(told), [=](const auto& t) { return t.first == method; }); known != std::end(told))
			return known->second;

		HMODULE module = nullptr;
		wchar_t path[MAX_PATH]{};
		if (!method || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(method), &module))
			return false;
		const DWORD length = GetModuleFileNameW(module, path, MAX_PATH);
		if (!length || length >= MAX_PATH)
			return false;
		std::transform(path, path + length, path, [](wchar_t c) { return c >= L'A' && c <= L'Z' ? wchar_t(c + 32) : c == L'/' ? L'\\' : c; });
		const std::wstring_view whole(path, length), name = whole.substr(whole.rfind(L'\\') + 1);
		// A game can have Direct3D's own in its folder, but a d3d12.dll there is somebody's who wants to be in between
		const bool is = name == L"d3d12core.dll" || name == L"d3d12sdklayers.dll" || name == L"d3d10warp.dll" || name.starts_with(L"igd12") ||
			(name == L"d3d12.dll" && whole.find(L"\\system32\\") != whole.npos) || whole.find(L"\\driverstore\\filerepository\\") != whole.npos;
		told[next++ % std::size(told)] = { method, is };
		return is;
	}
	inline bool (*genuine)(void*) = &OfDirect3D; // another one in the test

	// How often a list had other methods than the ones before it in their place, all of them Direct3D's or the driver's: a compute list's can be others than a
	// direct one's
	inline std::atomic<uint32_t> otherMethods = 0;

	// Whether object has a vtable of its own, inside of itself (after cuda_route.cpp's AdoptList). Such a one is written anew for each new object
	inline bool HasItsOwn(void* object, void** vtable)
	{
		MEMORY_BASIC_INFORMATION memory{};
		const auto at = reinterpret_cast<uintptr_t>(vtable), from = reinterpret_cast<uintptr_t>(object);
		return at > from && at - from < 0x10000 && VirtualQuery(vtable, &memory, sizeof(memory)) == sizeof(memory) && memory.Type == MEM_PRIVATE;
	}

	// Before anything is put into vtable, null: too many
	inline Vtable* See(void** vtable)
	{
		const auto end = vtables + vtableCount;
		if (const auto known = std::find_if(vtables, end, [&](const Vtable& v) { return v.address == vtable; }); known != end)
			return known;
		if (vtableCount == std::size(vtables))
			return nullptr;

		end->address = vtable;
		std::copy_n(vtable, Methods, end->methods);
		// With the dll's hooks in it, or where all of them have others over them already: a class's own vtable is in a dll,
		// a copy usually isn't
		MEMORY_BASIC_INFORMATION memory{};
		VirtualQuery(vtable, &memory, sizeof(memory));
		end->copy = std::find_first_of(vtable, vtable + Methods, installed, installed + installedCount) != vtable + Methods ||
			(memory.Type != MEM_IMAGE && std::any_of(vtables, end, [end](const Vtable& v) { return end->Same(v) > Methods / 2; }));
		vtableCount++;
		return end;
	}

	inline void Patch(void** vtable, size_t slot, void* hook)
	{
		if (std::find(installed, installed + installedCount, hook) == installed + installedCount &&
			installedCount < std::size(installed))
			installed[installedCount++] = hook;

		DWORD protection;
		VirtualProtect(&vtable[slot], sizeof(void*), PAGE_READWRITE, &protection);
		vtable[slot] = hook;
		VirtualProtect(&vtable[slot], sizeof(void*), protection, &protection);
	}

	// Count methods of one interface and what they were in every class that was hooked. Entries are filled before count
	// covers them, readers need no lock. After that only the originals of a vtable change that has come back for a new object
	template <size_t Count, size_t Most = 128> class Classes
	{
	public:
		using Hooks = std::pair<size_t, void*>[Count]; // slot and hook

		static constexpr size_t Max = Most;

		size_t Size() const { return count; }

		// Hooks object's class unless it is already. False: too many classes, a copy of one that can't be told, or a method of another mod's of
		// which nobody knows whether the hook is behind it. True: every hook runs
		//
		// A hook must never be its own original, neither directly nor behind another mod's. So in a copied vtable only
		// the methods that are what they were in the class it was copied from are hooked, and Direct3D's and the driver's own: the
		// others are hooks, the dll's own or ones the dll's may be behind
		bool Hook(void* object, const Hooks& hooks)
		{
			std::scoped_lock guard(lock);
			const auto address = *static_cast<void***>(object);
			// With none of the hooks in it nothing of another mod's in there can have one behind it
			const bool ours = std::any_of(hooks, hooks + Count, [=](const auto& h) { return address[h.first] == h.second; });
			bool hook[Count];
			void* original[Count];

			if (Entry* const known = Find(object))
			{
				// The vtable of a list that is gone can come back at the same place, for another list and without the hooks, and for a list of another
				// type with other methods. What is there otherwise is another mod's hook over the dll's, and stays
				bool others = false;
				for (size_t m = 0; m < Count; m++)
				{
					void* const method = address[hooks[m].first];
					original[m] = known->original[m].load(std::memory_order_relaxed);
					hook[m] = method == original[m];
					if (hook[m] || method == hooks[m].second)
						continue;
					if (genuine(method))
						original[m] = method, hook[m] = others = true;
					else if (!ours && HasItsOwn(object, address))
						return false;
				}
				if (others)
				{
					otherMethods++;
					for (size_t i = 0; i < Methods; i++)
						if (genuine(address[i]))
							known->vtable->methods[i] = address[i];
				}
				for (size_t m = 0; m < Count; m++)
				{
					// Nobody is in the hook by way of this vtable while its list is new
					known->original[m].store(original[m], std::memory_order_release);
					if (hook[m])
						Patch(address, hooks[m].first, hooks[m].second);
				}
				return true;
			}

			Vtable* const vtable = See(address);
			if (!vtable || count == Max)
				return false;

			const Entry* const source = vtable->copy ? CopiedFrom(*vtable) : nullptr;
			Entry& entry = entries[count];
			entry.vtable = vtable;
			bool others = false;

			for (size_t m = 0; m < Count; m++)
			{
				void* const method = address[hooks[m].first];
				if (!source && method == hooks[m].second)
					return false;
				original[m] = source ? source->original[m].load(std::memory_order_relaxed) : method;
				hook[m] = method == original[m];
				if (!hook[m] && method != hooks[m].second)
				{
					if (genuine(method))
						original[m] = method, hook[m] = others = true;
					else if (!ours && HasItsOwn(object, address))
						return false;
				}
			}
			otherMethods += others;
			for (size_t m = 0; m < Count; m++)
				entry.original[m].store(original[m], std::memory_order_relaxed);

			// The originals are in place before a hook of this class can run
			count = count + 1;
			PinThisModule();
			for (size_t m = 0; m < Count; m++)
				if (hook[m])
					Patch(address, hooks[m].first, hooks[m].second);
			return true;
		}

		bool Knows(void* object) const { return Find(object) != nullptr; }

		// For a hook, which only runs from a vtable that is in here or a copy of one. An unknown one falls back to the last
		// class's
		void* Original(void* object, size_t method) const
		{
			const Entry* entry = Find(object);
			return (entry ? entry : &entries[count - 1])->original[method].load(std::memory_order_acquire);
		}

	private:
		struct Entry
		{
			Vtable* vtable;
			std::atomic<void*> original[Count];
		};

		Entry* Find(void* object) { return const_cast<Entry*>(std::as_const(*this).Find(object)); }
		const Entry* Find(void* object) const
		{
			const auto address = *static_cast<void***>(object);
			// Asked for with every hooked call, and mostly for the same list as before
			static thread_local const Entry* last = nullptr;
			const size_t n = count;
			if (std::less_equal<>{}(+entries, last) && std::less<>{}(last, entries + n) && last->vtable->address == address)
				return last;
			for (size_t i = 0; i < n; i++)
				if (entries[i].vtable->address == address)
					return last = &entries[i];
			return nullptr;
		}

		// The class copy has the most methods of. Null when that one isn't in here: these hooks were never in it
		const Entry* CopiedFrom(const Vtable& copy) const
		{
			size_t most = 0;
			for (size_t i = 0; i < vtableCount; i++)
				if (&vtables[i] != &copy)
					most = (std::max)(most, copy.Same(vtables[i]));
			for (size_t i = 0; i < count; i++)
				if (copy.Same(*entries[i].vtable) == most)
					return &entries[i];
			return nullptr;
		}

		Entry entries[Max];
		std::atomic_size_t count = 0;
	};
} // namespace VtableHooks
