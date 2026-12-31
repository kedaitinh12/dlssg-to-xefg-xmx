// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
//
// An overlay that comes into a game that already runs (Rockstar's, for one) takes the first direct queue that it sees at work for the game's. The
// standalone shows its frames from a direct queue of its own in the game's process: an overlay that takes that one draws with the wrong queue, or never
// starts. So this one queue says that it is one for compute when it's asked, and goes on being what it is.
//
// Windows' own dlls are told the truth. Direct3D's debug layer asks as well and goes by the answer: with a queue for compute it took the lists to be wrong
// ones, and the device was lost 26 times in 30. With the truth for them it wasn't in 33.
//
// Off by default (HideQueue): only for a game whose overlay doesn't start with the standalone.
//
// After DiscreetQueue of the mGPU-Optiscaler-Plugin (src/adapters/dxgi/discreet_queue.cpp, GPL-3.0).

#include <Windows.h>

#include <d3d12.h>
#include <wrl/client.h>

#include <intrin.h>

#include <atomic>
#include <cstddef>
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
		if (!OfWindows(_ReturnAddress()))
			to->Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
		return to;
	}
	// Whether the code that asks is one of Windows' dlls
	static bool OfWindows(const void* asks) noexcept
	{
		HMODULE module = nullptr;
		wchar_t path[MAX_PATH]{}, windows[MAX_PATH]{};
		if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(asks), &module) ||
			GetModuleFileNameW(module, path, MAX_PATH) == 0u)
			return false;
		const UINT n = GetWindowsDirectoryW(windows, MAX_PATH);
		if (n != 0u && n < MAX_PATH && _wcsnicmp(path, windows, n) == 0 && path[n] == L'\\')
			return true;
		const wchar_t* const slash = std::wcsrchr(path, L'\\');
		for (const wchar_t* const own : { L"D3D12Core.dll", L"D3D12SDKLayers.dll", L"d3d10warp.dll" }) // a game can have its own
			if (slash && _wcsicmp(slash + 1, own) == 0)
				return true;
		return false;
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
