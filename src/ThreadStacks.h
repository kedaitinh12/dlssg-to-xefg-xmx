#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What every thread of this process is doing, for the log of a game that is frozen: where each one is, and the functions that it was called from, as
// places in the dlls ("d3d12core.dll+0x1a2b3"). Threads that are at the same place share a line.
//
// After the stall report in nr_pe_log.cpp of DLSSNR-RDNA3 (MIT, Copyright (c) 2026 mochizuki0323): a thread is held only for as long as its registers and its
// stack are copied, and nothing is allocated or locked meanwhile. A stack isn't unwound: of its words those are taken that point behind a call in a
// dll's code. What an old call left there can be among them, so of threads that only differ by a few of these the shortest list is shown. Which dll a place is in is asked of the memory and not of Windows' loader, whose lock a
// frozen thread may have.

#include <Windows.h>
#include <tlhelp32.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ThreadStacks
{
	// Whether what is before a place in code is a call. code: at least seven bytes, which end there
	inline bool AfterCall(const uint8_t* end) noexcept
	{
		const auto at = [end](int back) { return end[-back]; };
		if (at(5) == 0xE8 || (at(6) == 0xFF && (at(5) == 0x15 || (at(5) & 0xF8) == 0x90))) // of a place, of one in memory, of one beside a register
			return true;
		if (at(7) == 0xFF && (at(6) == 0x94 || (at(6) == 0x14 && at(5) == 0x25)))
			return true;
		if (at(2) == 0xFF && ((at(1) & 0xF8) == 0xD0 || (at(1) & 0xF8) == 0x10)) // of a register
			return true;
		if (at(3) == 0xFF && ((at(2) & 0xF8) == 0x50 || at(2) == 0x14))
			return true;
		return at(4) == 0xFF && at(3) == 0x54;
	}

	namespace detail
	{
		using MappedNameFn = DWORD(WINAPI*)(HANDLE, LPVOID, LPWSTR, DWORD);
		using DescribeFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
		inline MappedNameFn mappedName = nullptr;
		inline DescribeFn describe = nullptr;

		struct Module
		{
			uintptr_t base = 0, end = 0;
			std::vector<std::pair<uintptr_t, uintptr_t>> code;
			std::string name;
		};

		inline bool Readable(uintptr_t at, size_t size) noexcept
		{
			MEMORY_BASIC_INFORMATION m{};
			return VirtualQuery(reinterpret_cast<const void*>(at), &m, sizeof(m)) && m.State == MEM_COMMIT && m.Protect && !(m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) &&
				at + size <= reinterpret_cast<uintptr_t>(m.BaseAddress) + m.RegionSize;
		}

		inline Module Load(uintptr_t base)
		{
			Module m;
			if (!Readable(base, sizeof(IMAGE_DOS_HEADER)))
				return m;
			const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
			if (dos->e_magic != IMAGE_DOS_SIGNATURE || !Readable(base + static_cast<uintptr_t>(dos->e_lfanew), sizeof(IMAGE_NT_HEADERS)))
				return m;
			const auto* const nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + static_cast<uintptr_t>(dos->e_lfanew));
			if (nt->Signature != IMAGE_NT_SIGNATURE)
				return m;
			m.base = base;
			m.end = base + nt->OptionalHeader.SizeOfImage;
			const IMAGE_SECTION_HEADER* section = IMAGE_FIRST_SECTION(nt);
			for (unsigned i = 0; i < nt->FileHeader.NumberOfSections && Readable(reinterpret_cast<uintptr_t>(section), sizeof(*section)); ++i, ++section)
				if (section->Characteristics & IMAGE_SCN_MEM_EXECUTE)
					m.code.emplace_back(base + section->VirtualAddress, base + section->VirtualAddress + section->Misc.VirtualSize);
			wchar_t path[MAX_PATH]{};
			char name[MAX_PATH * 3]{};
			if (mappedName && mappedName(GetCurrentProcess(), reinterpret_cast<void*>(base), path, MAX_PATH - 1))
			{
				const wchar_t* const slash = std::wcsrchr(path, L'\\');
				WideCharToMultiByte(CP_UTF8, 0, slash ? slash + 1 : path, -1, name, sizeof(name) - 1, nullptr, nullptr);
			}
			if (!name[0])
				std::snprintf(name, sizeof(name), "a dll at %p", reinterpret_cast<void*>(base));
			m.name = name; // without its folder, which can have the player's name in it
			return m;
		}

		class Modules
		{
		public:
			// The dll that a place is in, or null
			const Module* At(uintptr_t a)
			{
				if (a < 0x10000u)
					return nullptr;
				const auto [region, isNew] = regions.try_emplace(a >> 16, 0u);
				if (isNew)
				{
					MEMORY_BASIC_INFORMATION m{};
					if (VirtualQuery(reinterpret_cast<const void*>(a), &m, sizeof(m)) && m.Type == MEM_IMAGE)
						region->second = reinterpret_cast<uintptr_t>(m.AllocationBase);
				}
				if (!region->second)
					return nullptr;
				auto it = all.find(region->second);
				if (it == all.end())
					it = all.emplace(region->second, Load(region->second)).first;
				return a >= it->second.base && a < it->second.end ? &it->second : nullptr;
			}
			std::string Name(uintptr_t a)
			{
				char text[MAX_PATH * 3 + 32];
				if (const Module* const m = At(a))
					std::snprintf(text, sizeof(text), "%s+0x%llx", m->name.c_str(), static_cast<unsigned long long>(a - m->base));
				else
					std::snprintf(text, sizeof(text), "%p", reinterpret_cast<void*>(a));
				return text;
			}
			bool IsReturn(uintptr_t a)
			{
				const Module* const m = At(a);
				if (!m)
					return false;
				for (const auto& [from, to] : m->code)
					if (a >= from + 7u && a < to)
						return Readable(a - 7u, 7u) && AfterCall(reinterpret_cast<const uint8_t*>(a));
				return false;
			}

		private:
			std::map<uintptr_t, Module> all;
			std::map<uintptr_t, uintptr_t> regions; // 64 KB each: the dll that it's in
		};

		// The same place, and all callers of the one among the other's, in their order, with no more than a few between them
		inline bool SameButForLeftovers(const std::vector<uintptr_t>& a, const std::vector<uintptr_t>& b) noexcept
		{
			const std::vector<uintptr_t>&few = a.size() < b.size() ? a : b, &many = a.size() < b.size() ? b : a;
			if (few.front() != many.front() || many.size() - few.size() > 4u || (few.size() == 1u && many.size() != 1u))
				return false;
			size_t at = 0u;
			for (const uintptr_t place : many)
				at += at < few.size() && few[at] == place;
			return at == few.size();
		}
	} // namespace detail

	// What Take needs of Windows' loader. Before anything is frozen
	inline void Prepare() noexcept
	{
		if (const HMODULE kernel = GetModuleHandleW(L"kernel32.dll"))
		{
			detail::mappedName = reinterpret_cast<detail::MappedNameFn>(reinterpret_cast<void*>(GetProcAddress(kernel, "K32GetMappedFileNameW")));
			detail::describe = reinterpret_cast<detail::DescribeFn>(reinterpret_cast<void*>(GetProcAddress(kernel, "GetThreadDescription")));
		}
	}

	// The lines for the log. Of every thread but the one that asks
	inline std::vector<std::string> Take()
	{
		constexpr size_t kStack = 256u * 1024u, kFrames = 32u;
		const std::unique_ptr<uint8_t[]> stack(new uint8_t[kStack]);
		std::vector<DWORD> threads;
		if (const HANDLE all = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0); all != INVALID_HANDLE_VALUE)
		{
			THREADENTRY32 t{};
			t.dwSize = sizeof(t);
			for (BOOL more = Thread32First(all, &t); more; more = Thread32Next(all, &t))
				if (t.th32OwnerProcessID == GetCurrentProcessId() && t.th32ThreadID != GetCurrentThreadId())
					threads.push_back(t.th32ThreadID);
			CloseHandle(all);
		}

		detail::Modules modules;
		std::vector<std::pair<std::vector<uintptr_t>, std::string>> found; // where, and who is there
		for (const DWORD id : threads)
		{
			const HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, FALSE, id);
			if (!thread)
				continue;
			std::string who = std::to_string(id);
			PWSTR description = nullptr;
			if (detail::describe && SUCCEEDED(detail::describe(thread, &description)) && description)
			{
				char name[128]{};
				WideCharToMultiByte(CP_UTF8, 0, description, -1, name, sizeof(name) - 1, nullptr, nullptr);
				LocalFree(description);
				if (name[0])
					who += " \"" + std::string(name) + "\"";
			}
			if (SuspendThread(thread) == static_cast<DWORD>(-1))
			{
				CloseHandle(thread);
				continue;
			}
			// Held: nothing that allocates or locks until it goes on
			CONTEXT context;
			std::memset(&context, 0, sizeof(context));
			context.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
			const bool known = GetThreadContext(thread, &context) != 0;
#if defined(_M_IX86) || defined(__i386__)
			const uintptr_t top = known ? context.Esp : 0u, at = known ? context.Eip : 0u;
#else
			const uintptr_t top = known ? static_cast<uintptr_t>(context.Rsp) : 0u, at = known ? static_cast<uintptr_t>(context.Rip) : 0u;
#endif
			size_t copied = 0u;
			MEMORY_BASIC_INFORMATION memory{};
			if (top && VirtualQuery(reinterpret_cast<const void*>(top), &memory, sizeof(memory)) && memory.State == MEM_COMMIT && !(memory.Protect & (PAGE_GUARD | PAGE_NOACCESS)))
			{
				copied = reinterpret_cast<uintptr_t>(memory.BaseAddress) + memory.RegionSize - top;
				copied = copied < kStack ? copied : kStack;
				std::memcpy(stack.get(), reinterpret_cast<const void*>(top), copied);
			}
			ResumeThread(thread);
			CloseHandle(thread);

			std::vector<uintptr_t> where{ at }; // 0: not known
			for (size_t i = 0u; i + sizeof(uintptr_t) <= copied && where.size() <= kFrames; i += sizeof(uintptr_t))
			{
				uintptr_t word = 0u;
				std::memcpy(&word, stack.get() + i, sizeof(word));
				if (modules.IsReturn(word))
					where.push_back(word);
			}
			const auto same = std::find_if(found.begin(), found.end(), [&](const auto& f) { return detail::SameButForLeftovers(f.first, where); });
			if (same == found.end())
			{
				found.emplace_back(std::move(where), std::move(who));
				continue;
			}
			if (where.size() < same->first.size())
				same->first = std::move(where);
			if (same->second.size() < 300u)
				same->second += ", " + who;
		}

		std::vector<std::string> lines{ std::to_string(threads.size()) + " threads, each where it is and what it was called from:" };
		for (const auto& [where, who] : found)
		{
			std::string line = "  thread " + who + " at " + (where.front() ? modules.Name(where.front()) : "?");
			for (size_t i = 1u; i < where.size(); ++i)
				line += (i == 1u ? ", from " : " < ") + modules.Name(where[i]);
			lines.push_back(std::move(line));
		}
		return lines;
	}

	// Whether Windows takes the process's window for one that doesn't answer any more: five seconds without a look at its messages
	inline bool WindowHangs() noexcept
	{
		bool hangs = false;
		EnumWindows([](HWND window, LPARAM to) -> BOOL
			{
				DWORD process = 0;
				GetWindowThreadProcessId(window, &process);
				if (process != GetCurrentProcessId() || !IsWindowVisible(window) || !IsHungAppWindow(window))
					return TRUE;
				*reinterpret_cast<bool*>(to) = true;
				return FALSE;
			}, reinterpret_cast<LPARAM>(&hangs));
		return hangs;
	}
} // namespace ThreadStacks
