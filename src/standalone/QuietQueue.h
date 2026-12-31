// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
//
// An overlay that comes into a game that already runs (Rockstar's, for one) takes the first direct queue that it sees at work for the game's. The
// standalone shows its frames from a direct queue of its own in the game's process: an overlay that takes that one draws with the wrong queue, or never
// starts. So this one queue says that it is one for compute when it's asked, and goes on being what it is.
//
// Off by default (HideQueue). In the test's Direct3D 9 game with FindInterface on Windows' software renderer the device is lost with it, 14 times in 15, and
// never without: "Command lists must be closed before execution". Why isn't known yet.
//
// After DiscreetQueue of the mGPU-Optiscaler-Plugin (src/adapters/dxgi/discreet_queue.cpp, GPL-3.0).

#include <Windows.h>

#include <d3d12.h>
#include <wrl/client.h>

#include <intrin.h>

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cwchar>
#include <utility>
#include <vector>

namespace xemfg_standalone
{
// To be made after the swap chain, which asks the queue what it is, and to be gone before the queue. Nobody uses the queue meanwhile
class QuietQueue
{
public:
	explicit QuietQueue(ID3D12CommandQueue* of) : queue(Behind(of)), own(Table())
	{
		// The new versions of Direct3D 12 have more methods than the header, and what is before the first one says of what class it is
		size_t methods = 0u;
		while (IsCode(own[methods]))
			++methods;
		if (methods <= kGetDesc)
			return;
		table.assign(own - 1, own + methods);
		Original().store(reinterpret_cast<GetDescFn>(table[1u + kGetDesc]), std::memory_order_release);
		table[1u + kGetDesc] = reinterpret_cast<void*>(&Desc);
		Table() = table.data() + 1;
	}
	~QuietQueue()
	{
		if (!table.empty() && Table() == table.data() + 1) // else someone has put another one over it, which may know this one
			Table() = own;
		else if (!table.empty())
			new std::vector<void*>(std::move(table)); // stays for as long as the process
	}
	QuietQueue(const QuietQueue&) = delete;
	QuietQueue& operator=(const QuietQueue&) = delete;
	bool Quiet() const noexcept { return !table.empty(); }

private:
	static constexpr size_t kGetDesc = 18u; // of ID3D12CommandQueue
	// A method that gives back a structure gets the place for it as its first parameter
	using GetDescFn = D3D12_COMMAND_QUEUE_DESC*(STDMETHODCALLTYPE*)(ID3D12CommandQueue*, D3D12_COMMAND_QUEUE_DESC*);
	static std::atomic<GetDescFn>& Original() noexcept
	{
		static std::atomic<GetDescFn> f{ nullptr }; // Direct3D 12's, the same for every queue
		return f;
	}
	static D3D12_COMMAND_QUEUE_DESC* STDMETHODCALLTYPE Desc(ID3D12CommandQueue* self, D3D12_COMMAND_QUEUE_DESC* to)
	{
		Original().load(std::memory_order_acquire)(self, to);
		const bool windows = OfWindows(_ReturnAddress());
		if (!windows || GetEnvironmentVariableW(L"XEMFG_QUIET_ALL", nullptr, 0u) != 0u)
			to->Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
		return to;
	}
	// Direct3D, DXGI and the driver ask as well, and go by the answer
	static bool OfWindows(const void* asks) noexcept
	{
		HMODULE module = nullptr;
		wchar_t path[MAX_PATH]{}, windows[MAX_PATH]{};
		if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(asks), &module) ||
			GetModuleFileNameW(module, path, MAX_PATH) == 0u)
			return false;
		const wchar_t* const name = std::wcsrchr(path, L'\\') ? std::wcsrchr(path, L'\\') + 1 : path;
		const UINT n = GetWindowsDirectoryW(windows, MAX_PATH);
		bool is = n != 0u && n < MAX_PATH && _wcsnicmp(path, windows, n) == 0 && path[n] == L'\\';
		for (const wchar_t* const own : { L"D3D12Core.dll", L"d3d12SDKLayers.dll", L"d3d10warp.dll" }) // a game can have its own
			is = is || _wcsicmp(name, own) == 0;
		static std::atomic<int> said{ 0 };
		if (said.fetch_add(1) < 40)
			if (std::FILE* f = nullptr; _wfopen_s(&f, L"quiet-askers.txt", L"a") == 0 && f)
			{
				std::fwprintf(f, L"asked by %ls%ls\n", name, is ? L", of Windows" : L"");
				std::fclose(f);
			}
		return is;
	}
	static bool IsCode(const void* at) noexcept
	{
		MEMORY_BASIC_INFORMATION m{};
		return VirtualQuery(at, &m, sizeof(m)) != 0 && m.State == MEM_COMMIT &&
			(m.Protect & (PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY)) != 0;
	}
	// ReShade puts a queue of its own around one, and an overlay's hooks see the one inside
	static Microsoft::WRL::ComPtr<ID3D12CommandQueue> Behind(ID3D12CommandQueue* of)
	{
		static constexpr GUID kInside{ 0x7f2c9a11, 0x3b4e, 0x4d6a, { 0x81, 0x2f, 0x5e, 0x9c, 0xd3, 0x7a, 0x1b, 0x42 } }; // from ReShade 6.7 on
		Microsoft::WRL::ComPtr<IUnknown> inside;
		Microsoft::WRL::ComPtr<ID3D12CommandQueue> found;
		if (SUCCEEDED(of->QueryInterface(kInside, reinterpret_cast<void**>(inside.GetAddressOf()))) && inside && SUCCEEDED(inside.As(&found)))
			return found;
		return of;
	}
	void**& Table() const noexcept { return *reinterpret_cast<void***>(queue.Get()); }

	const Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
	void** const own;
	std::vector<void*> table;
};
} // namespace xemfg_standalone
