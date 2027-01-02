#include "VulkanHost.h"
#include "VulkanCoopMat.h"

#include "../Log.h"
#include "../AmdLinAlgUnlock.h"
#include "../Plugin.h"
#include "../VulkanPrograms.h"
#include "../WineCompat.h"
#include "../HwSpin.h"
#include "../pacing/PacingPolicy.h"
#include "VulkanPolicy.h"
#include "VulkanFeatureChain.h"
#include "FindHudlessVk.h"
#include "RayQueryWave32.h"
#include "RemixRadeon.h"
#include "VulkanTensor.h"
#include "../MfgPort/Wmma/wmma_route.h"
#include "../rr/OpenRrVk.h"

#include <MinHook.h>
#ifdef _MSC_VER
#include <intrin.h>
#define XEFG_RETURN_ADDRESS() _ReturnAddress()
#else
#define XEFG_RETURN_ADDRESS() __builtin_return_address(0)
#endif

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cwchar>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

// See VulkanHost.h. The hooks are MinHook inline detours on vulkan-1.dll's own vkCreateInstance and vkCreateDevice, so
// they catch the game however it got those functions: linked, GetProcAddress, vkGetInstanceProcAddr, a cached pointer.
// An overlay or a layer that hooks the same functions chains with them, MinHook follows the jump an earlier hook left.

namespace
{
	constexpr size_t MaxInstances = 16;
	constexpr size_t MaxDevices = 64;
	constexpr size_t MaxSwapchains = 64;
	constexpr wchar_t LoaderName[] = L"vulkan-1.dll";
	constexpr DWORD HighResTimerFlag = 0x00000002u; // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION

	struct State
	{
		// The maps and the strings, held briefly and never while calling out
		std::shared_mutex instanceLifecycleMutex;
		std::mutex mutex;
		std::vector<std::pair<VkInstance, uint32_t>> instances; // live instances in creation order (newest checked first)
		std::unordered_set<VkInstance> ignoredInstances; // skipped translation-layer / internal WMMA bridge instances
		std::unordered_set<VkInstance> remixInstances;   // RTX Remix's, where they are prepared as a game's own (RemixFrames)
		std::map<VkDevice, VulkanHost::DeviceRecord> devices;
		std::map<VkSwapchainKHR, VkPresentModeKHR> swapchains;
		std::map<VkPhysicalDevice, std::string> refused;
		std::string detail;
		std::string lastRefusal;
		VulkanRuntime::Hooks hooks = VulkanRuntime::Hooks::Off;

		// Start and the load hook installing the hooks. loaderHooked is also read by the load hook without the lock
		std::mutex install;
		bool started = false;
		std::atomic_bool loaderHooked = false;

		std::atomic_bool enabled = true;
		std::atomic_uint32_t instanceCalls = 0;
		std::atomic_uint32_t deviceCalls = 0;
		std::atomic_uint32_t prepared = 0;

		using DestroyInstanceFn = void(VKAPI_PTR*)(VkInstance, const VkAllocationCallbacks*);

		PFN_vkGetInstanceProcAddr loaderGipa = nullptr;
		PFN_vkGetDeviceProcAddr loaderGdpa = nullptr;
		PFN_vkCreateInstance createInstance = nullptr;
		DestroyInstanceFn destroyInstance = nullptr;
		PFN_vkCreateDevice createDevice = nullptr;
		PFN_vkCreateSwapchainKHR createSwapchain = nullptr;
		PFN_vkDestroySwapchainKHR destroySwapchain = nullptr;
		PFN_vkQueuePresentKHR queuePresent = nullptr;
		void* rawCreateInstance = nullptr;
		void* rawDestroyInstance = nullptr;
		void* rawCreateDevice = nullptr;
		void* rawGetDeviceProcAddr = nullptr;
		void* rawCreateSwapchain = nullptr;
		void* rawDestroySwapchain = nullptr;
		void* rawQueuePresent = nullptr;
		std::atomic<PFN_vkCreateInstance> gipaCreateInstance = nullptr;
		std::atomic<DestroyInstanceFn> gipaDestroyInstance = nullptr;
		std::atomic<PFN_vkCreateDevice> gipaCreateDevice = nullptr;
		std::atomic<PFN_vkGetDeviceProcAddr> gipaGetDeviceProcAddr = nullptr;
		std::atomic<PFN_vkCreateSwapchainKHR> gipaCreateSwapchain = nullptr;
		std::atomic<PFN_vkDestroySwapchainKHR> gipaDestroySwapchain = nullptr;
		std::atomic<PFN_vkQueuePresentKHR> gipaQueuePresent = nullptr;
		std::atomic<PFN_vkCreateSwapchainKHR> gdpaCreateSwapchain = nullptr;
		std::atomic<PFN_vkDestroySwapchainKHR> gdpaDestroySwapchain = nullptr;
		std::atomic<PFN_vkQueuePresentKHR> gdpaQueuePresent = nullptr;
		std::atomic<PFN_vkCreateSwapchainKHR> icdCreateSwapchain = nullptr;
		std::atomic<PFN_vkDestroySwapchainKHR> icdDestroySwapchain = nullptr;
		std::atomic<PFN_vkQueuePresentKHR> icdQueuePresent = nullptr;
		void* hookedIcdCreateSwap = nullptr;
		void* hookedIcdDestroySwap = nullptr;
		void* hookedIcdQueuePresent = nullptr;
		std::atomic_bool icdCreateSwapActive = false;
		std::atomic_bool icdDestroySwapActive = false;
		std::atomic_bool icdQueuePresentActive = false;
		std::atomic<PFN_vkGetInstanceProcAddr> icdGipaTramp = nullptr;
		std::atomic<PFN_vkGetDeviceProcAddr> icdGdpaTramp = nullptr;
		void* hookedIcdGipa = nullptr;
		void* hookedIcdGdpa = nullptr;
		std::atomic<void*> capturedIcdCreateSwap = nullptr;
		std::atomic<void*> capturedIcdDestroySwap = nullptr;
		std::atomic<void*> capturedIcdQueuePresent = nullptr;
		std::atomic_bool icdCreateSwapIsNative = false;
		HMODULE loaderModule = nullptr;
		bool gipaHooked = false;
		bool gdpaHooked = false;
		std::atomic_bool presentHooked = false;
		std::atomic_bool gdpaPresentLogged = false;

		// Opt-in AMD Anti-Lag 2 (VK_AMD_anti_lag) paired PRESENT + INPUT markers around vkQueuePresentKHR
		VkDevice antiLagDevice = VK_NULL_HANDLE;
		VkInstance antiLagInstance = VK_NULL_HANDLE;
		uint32_t antiLagVendor = 0;
		uint32_t antiLagDriver = 0; // VkDriverId
		bool antiLagGameOwned = false;
		void* antiLagUpdateFn = nullptr;
		std::unordered_map<VkSwapchainKHR, VkDevice> swapchainDevices;
		std::atomic_bool antiLagActive = false;
		std::atomic_bool antiLagHasOpenFrame = false;
		std::atomic_uint64_t antiLagFrameIndex = 0;
		std::atomic_uint32_t antiLagGenCount = 0;
		std::atomic_uint32_t antiLagPresentsInBatch = 0;
		std::atomic_bool antiLagRests = false; // VulkanPolicy::AmdAntiLagRests, for the menu

		// Dedicated lock for low-overhead present pacing
		std::mutex pacerMutex;
		VulkanPolicy::PresentPacer pacer;
		std::atomic_bool timerPeriodRaised = false;
		std::atomic_bool hwPacingActive = false;
		std::atomic_bool vkPresentMeteringActive = false;
		std::atomic_bool vkMeterBatchPending = false;
		std::atomic_bool vkMeterActiveLogged = false;
		std::atomic_uint32_t vkMeterGenCount = 0;
		std::atomic_bool pacingLogged = false;
		std::atomic_bool autoSleepSpin = false;
		std::atomic_uint32_t cpuOverrunStreak = 0;
		std::atomic_uint32_t cpuCleanStreak = 0;
		std::atomic_bool translationSkipLogged = false;
		std::atomic_bool selfSkipLogged = false;

		// Lightweight present-pacing diagnostics (atomic counters; logged once + every 5s up to 12 times)
		std::atomic_bool firstPresentLogged = false;
		std::atomic_uint64_t diagPresentCalls = 0;
		std::atomic_uint64_t diagPresentPaced = 0;
		std::atomic_uint64_t diagPresentFifo = 0;
		std::atomic_uint64_t diagPresentWaitSumUs = 0;
		std::atomic_uint64_t diagLastLogNs = 0;
		std::atomic_uint32_t diagLogCount = 0;
		std::atomic_bool diagPreFgLogged = false;
		std::atomic_bool diagFgWindowStarted = false;
	};

	// Leaked on purpose: a game's thread can call the hooks while the process exits, after the static destructors
	State& S()
	{
		static State* state = new State;
		return *state;
	}

	template <class T> T* FindStruct(const void* next, VkStructureType type)
	{
		for (unsigned links = 0; next && links < 64; ++links)
		{
			auto* base = static_cast<const VkBaseInStructure*>(next);

			if (base->sType == type)
				return reinterpret_cast<T*>(const_cast<VkBaseInStructure*>(base));

			next = base->pNext;
		}

		return nullptr;
	}

	void SetHookState(VulkanRuntime::Hooks hooks, std::string detail)
	{
		State& s = S();
		std::lock_guard lock(s.mutex);
		s.hooks = hooks;
		s.detail = std::move(detail);
	}

	VulkanPolicy::PacingMode GetPacingMode() noexcept
	{
		static const VulkanPolicy::PacingMode mode = [] {
			wchar_t value[16]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_VK_PACING", value, 16);
			if (len && len < 16)
			{
				if (value[0] == L'0' || _wcsicmp(value, L"off") == 0 || _wcsicmp(value, L"false") == 0)
					return VulkanPolicy::PacingMode::Off;
				if (_wcsicmp(value, L"force") == 0 || _wcsicmp(value, L"always") == 0)
					return VulkanPolicy::PacingMode::Force;
			}
			return VulkanPolicy::PacingMode::Auto;
		}();
		return mode;
	}

	bool PacingActive(const State& s)
	{
		const VulkanPolicy::PacingMode mode = GetPacingMode();
		const bool hwPacing = s.hwPacingActive.load(std::memory_order_relaxed);
		const bool active = VulkanPolicy::ResolveCpuPacer(mode, hwPacing);
		if (mode == VulkanPolicy::PacingMode::Force && hwPacing)
		{
			static std::atomic<bool> loggedForceIgnored{ false };
			if (!loggedForceIgnored.exchange(true, std::memory_order_relaxed))
				Log::Info("vk_pacing {{\"force\":\"ignored\",\"reason\":\"hw_metering_active\"}}");
		}
		return active;
	}

	uint32_t GetSwapchainBufferTarget() noexcept
	{
		static const uint32_t target = [] {
			wchar_t value[32]{};
			const DWORD len = GetEnvironmentVariableW(L"XEFG_VK_SWAPCHAIN_BUFFERS", value, 32);
			if (len && len < 32)
				return VulkanPolicy::ParseSwapchainBufferTarget(std::wstring_view(value, len), 8u);
			return 8u;
		}();
		return target;
	}

	uint64_t NowNs() noexcept
	{
		static const uint64_t freq = [] {
			LARGE_INTEGER f{};
			QueryPerformanceFrequency(&f);
			return f.QuadPart > 0 ? static_cast<uint64_t>(f.QuadPart) : 10'000'000ull;
		}();
		LARGE_INTEGER counter{};
		QueryPerformanceCounter(&counter);
		const uint64_t ticks = counter.QuadPart > 0 ? static_cast<uint64_t>(counter.QuadPart) : 0ull;
		const uint64_t sec = ticks / freq;
		const uint64_t rem = ticks % freq;
		return sec * 1'000'000'000ull + (rem * 1'000'000'000ull) / freq;
	}

	// Sub-millisecond wait using a per-thread Windows 10/11 high-resolution waitable timer (avoiding winmm.dll
	// which OptiScaler frequently proxies) plus a short QPC spin-wait tail.
	void WaitPreciseNs(uint64_t waitNs) noexcept
	{
		if (waitNs == 0)
			return;

		const uint64_t deadline = NowNs() + waitNs;
		static const bool lowCoreCpu = []() noexcept {
			const unsigned hc = std::thread::hardware_concurrency();
			return hc > 0u && hc <= 6u;
		}();
		// Alt-Tab / minimized window guard: skip pacer sleep/spin while the game window is minimized.
		{
			using IsIconicFn = BOOL(WINAPI*)(HWND);
			using GetWindowThreadProcessIdFn = DWORD(WINAPI*)(HWND, DWORD*);
			static const auto isIconicFn = [] {
				const HMODULE u32 = GetModuleHandleW(L"user32.dll");
				return u32 ? reinterpret_cast<IsIconicFn>(GetProcAddress(u32, "IsIconic")) : nullptr;
			}();
			static const auto getWndPidFn = [] {
				const HMODULE u32 = GetModuleHandleW(L"user32.dll");
				return u32 ? reinterpret_cast<GetWindowThreadProcessIdFn>(GetProcAddress(u32, "GetWindowThreadProcessId")) : nullptr;
			}();
			static std::atomic<HWND> sGameHwnd{ nullptr };
			static const DWORD sSelfPid = GetCurrentProcessId();
			if (isIconicFn && getWndPidFn)
			{
				if (HWND fg = GetForegroundWindow())
				{
					DWORD fgPid = 0;
					getWndPidFn(fg, &fgPid);
					if (fgPid == sSelfPid)
						sGameHwnd.store(fg, std::memory_order_relaxed);
				}
				if (HWND gameHwnd = sGameHwnd.load(std::memory_order_relaxed))
				{
					if (isIconicFn(gameHwnd))
						return;
				}
			}
		}
		State& s = S();
		const bool underWine = WineCompat::IsWineOrProton();
		const bool userSleepSpin = Plugin::options.pacingSpinlockSleep.load(std::memory_order_relaxed);
		const bool sleepSpin = userSleepSpin || lowCoreCpu || underWine || s.autoSleepSpin.load(std::memory_order_relaxed);
		const uint64_t SpinTailNs = sleepSpin ? 250'000ull : 1'200'000ull; // 0.25 ms sleep-friendly tail vs 1.2 ms QPC spin tail

		using CreateWaitableTimerExWFn = HANDLE(WINAPI*)(void*, LPCWSTR, DWORD, DWORD);
		static const auto createTimerEx = [] {
			const HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
			return k32 ? reinterpret_cast<CreateWaitableTimerExWFn>(GetProcAddress(k32, "CreateWaitableTimerExW")) : nullptr;
		}();

		struct ThreadTimer
		{
			HANDLE handle = nullptr;
			~ThreadTimer() { if (handle) CloseHandle(handle); }
		};
		static thread_local ThreadTimer timer;
		static thread_local bool timerAttempted = false;
		if (!timerAttempted)
		{
			timerAttempted = true;
			if (createTimerEx)
				timer.handle = createTimerEx(nullptr, nullptr, HighResTimerFlag, 0x001F0003u /* TIMER_ALL_ACCESS */);
		}

		uint64_t now = NowNs();
		if (now + SpinTailNs < deadline)
		{
			const uint64_t sleepNs = (deadline - now) - SpinTailNs;
			if (timer.handle)
			{
				LARGE_INTEGER due{};
				due.QuadPart = -static_cast<int64_t>(sleepNs / 100ull); // relative 100 ns intervals
				if (due.QuadPart < 0 && SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, 0))
					WaitForSingleObject(timer.handle, 50u);
			}
			else if (sleepNs >= 2'000'000ull)
			{
				Sleep(static_cast<DWORD>(sleepNs / 1'000'000ull));
			}
		}

		static std::atomic<bool> sLoggedSpinMethod{ false };
		if (!sLoggedSpinMethod.exchange(true, std::memory_order_relaxed))
		{
			const auto m = underWine ? HwSpin::Method::Yield : HwSpin::GetState().method;
			Log::Info("Vulkan pacing spin tail: {} (wine={})", HwSpin::MethodName(m), underWine ? "true" : "false");
		}
		HwSpin::SpinUntilNs(deadline, &NowNs, sleepSpin, underWine);

		// Auto-adaptive CPU-bound detection: if wait overshoots deadline by >0.75 ms for 6 consecutive presents
		// (OS scheduler starvation), automatically engage sleep-friendly 0.25 ms tail to yield CPU back to the game.
		if (!userSleepSpin && !lowCoreCpu && !underWine)
		{
			const uint64_t endNs = NowNs();
			if (endNs > deadline + 750'000ull)
			{
				s.cpuCleanStreak.store(0, std::memory_order_relaxed);
				if (s.cpuOverrunStreak.fetch_add(1, std::memory_order_relaxed) + 1u >= 6u)
					s.autoSleepSpin.store(true, std::memory_order_relaxed);
			}
			else if (endNs <= deadline + 250'000ull)
			{
				s.cpuOverrunStreak.store(0, std::memory_order_relaxed);
				if (s.autoSleepSpin.load(std::memory_order_relaxed) &&
					s.cpuCleanStreak.fetch_add(1, std::memory_order_relaxed) + 1u >= 60u)
				{
					s.autoSleepSpin.store(false, std::memory_order_relaxed);
					s.cpuCleanStreak.store(0, std::memory_order_relaxed);
				}
			}
		}
	}

	// ----------------------------------------------------------------------------------------------- instance

	struct InstanceEdit
	{
		VkInstanceCreateInfo info{};
		VkApplicationInfo application{};
	};

	uint32_t RequestedVersion(const VkInstanceCreateInfo* info)
	{
		return info->pApplicationInfo && info->pApplicationInfo->apiVersion ? info->pApplicationInfo->apiVersion
		                                                                  : VK_API_VERSION_1_0;
	}

	bool ContainsInsensitive(const char* haystack, const char* needle) noexcept
	{
		if (!haystack || !needle || !*needle)
			return false;
		for (const char* p = haystack; *p; ++p)
		{
			const char* a = p;
			const char* b = needle;
			while (*a && *b)
			{
				const unsigned char ca = static_cast<unsigned char>(*a);
				const unsigned char cb = static_cast<unsigned char>(*b);
				const unsigned char la = (ca >= 'A' && ca <= 'Z') ? static_cast<unsigned char>(ca + 32) : ca;
				const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? static_cast<unsigned char>(cb + 32) : cb;
				if (la != lb)
					break;
				++a;
				++b;
			}
			if (!*b)
				return true;
		}
		return false;
	}

	bool ContainsInsensitiveW(const wchar_t* haystack, const wchar_t* needle) noexcept
	{
		if (!haystack || !needle || !*needle)
			return false;
		for (const wchar_t* p = haystack; *p; ++p)
		{
			const wchar_t* a = p;
			const wchar_t* b = needle;
			while (*a && *b)
			{
				wchar_t la = (*a >= L'A' && *a <= L'Z') ? static_cast<wchar_t>(*a + 32) : *a;
				wchar_t lb = (*b >= L'A' && *b <= L'Z') ? static_cast<wchar_t>(*b + 32) : *b;
				if (la != lb)
					break;
				++a;
				++b;
			}
			if (!*b)
				return true;
		}
		return false;
	}

	// On Wine / Proton (Linux), D3D12/D3D11 games run through VKD3D-Proton or DXVK, which create internal
	// Vulkan instances and devices inside d3d12.dll / d3d12core.dll / dxgi.dll / d3d11.dll.
	// Mutating those internal instances/devices (extensions, pNext chains, swapchains) crashes VKD3D-Proton.
	thread_local int gInternalBridgeBypassDepth = 0;

	bool IsInternalBridgeBypassed() noexcept
	{
		return gInternalBridgeBypassDepth > 0;
	}

	HMODULE SelfModule() noexcept
	{
		HMODULE mod = nullptr;
		GetModuleHandleExW(
			GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			reinterpret_cast<LPCWSTR>(&SelfModule), &mod);
		return mod;
	}

	bool IsSelfModuleCaller(const void* caller) noexcept
	{
		if (!caller)
			return false;
		static const HMODULE self = SelfModule();
		if (!self)
			return false;
		HMODULE mod = nullptr;
		if (!GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(caller), &mod) || !mod)
			return false;
		return mod == self;
	}

	std::string DescribeModuleOfAddress(const void* addr) noexcept
	{
		if (!addr)
			return "null";
		HMODULE mod = nullptr;
		if (!GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(addr), &mod) || !mod)
			return "unknown";
		wchar_t path[MAX_PATH]{};
		const DWORD len = GetModuleFileNameW(mod, path, MAX_PATH);
		if (len == 0 || len >= MAX_PATH)
			return "unknown";
		const wchar_t* base = path;
		for (DWORD i = 0; i < len; ++i)
		{
			if (path[i] == L'\\' || path[i] == L'/')
				base = path + i + 1;
		}
		std::string out;
		out.reserve(64);
		for (const wchar_t* p = base; *p; ++p)
			out.push_back((*p >= 0x20 && *p < 0x7F) ? static_cast<char>(*p) : '?');
		return out.empty() ? std::string("unknown") : out;
	}

	bool IsReadableMemory(const void* ptr, size_t bytes) noexcept
	{
		if (!ptr || bytes == 0)
			return false;
		MEMORY_BASIC_INFORMATION mbi{};
		if (VirtualQuery(ptr, &mbi, sizeof(mbi)) != sizeof(mbi))
			return false;
		if (mbi.State != MEM_COMMIT)
			return false;
		if ((mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
			return false;
		const DWORD baseProt = mbi.Protect & 0xFFu;
		const bool readable =
			baseProt == PAGE_READONLY ||
			baseProt == PAGE_READWRITE ||
			baseProt == PAGE_WRITECOPY ||
			baseProt == PAGE_EXECUTE_READ ||
			baseProt == PAGE_EXECUTE_READWRITE ||
			baseProt == PAGE_EXECUTE_WRITECOPY;
		if (!readable)
			return false;
		const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
		const uintptr_t regionEnd = reinterpret_cast<uintptr_t>(mbi.BaseAddress) + mbi.RegionSize;
		return start <= regionEnd && (regionEnd - start) >= bytes;
	}

	bool IsUnsafeShortStub(const void* proc) noexcept
	{
		if (!IsReadableMemory(proc, 14u))
			return true;
		const auto* b = reinterpret_cast<const uint8_t*>(proc);
		// Already detoured by OptiScaler/overlay (JMP rel32, JMP rel8, or JMP [rip+disp32]).
		if (b[0] == 0xE9 || b[0] == 0xEB || (b[0] == 0xFF && b[1] == 0x25))
			return true;
		// Short loader device-dispatch trampoline: mov rax, [rcx] (48 8B 01) + jmp [rax+disp8/disp32] (FF 60 / FF A0).
		// Safe only when followed by INT3/NOP padding out to >= 14 bytes; tightly packed stubs risk corrupting
		// adjacent functions if MinHook falls back to an absolute jump (e.g. Longshot / custom loaders).
		if (b[0] == 0x48 && b[1] == 0x8B && b[2] == 0x01 && b[3] == 0xFF && (b[4] == 0x60 || b[4] == 0xA0))
		{
			const size_t stubLen = (b[4] == 0x60) ? 6u : 9u;
			for (size_t i = stubLen; i < 14u; ++i)
			{
				if (b[i] != 0xCC && b[i] != 0x90)
					return true;
			}
		}
		return false;
	}

	// A function that MinHook can be put on. In Vulkan's loader not all of them are
	bool CanBeHooked(const void* code) noexcept
	{
		HMODULE module = nullptr;
		const bool loaders = GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(code), &module) &&
			module == S().loaderModule;
		return !loaders || !IsUnsafeShortStub(code);
	}

	// Reads VkLayerDispatchTable::GetDeviceProcAddr (slot 0 of the dispatch table stored at *(void***)device).
	// This bypasses OptiScaler's Detours hooks on vulkan-1.dll exports so device-level hooks attach downstream of
	// OptiScaler and Streamline (sl.dlss_g), directly on the ICD / bottom Vulkan layer.
	PFN_vkGetDeviceProcAddr ResolveDispatchTableGdpa(const State& s, VkDevice device, std::string& moduleOut) noexcept
	{
		if (!device || !IsReadableMemory(device, sizeof(void*)))
			return nullptr;
		void* const* dispatchTable = *reinterpret_cast<void* const* const*>(device);
		if (!dispatchTable || !IsReadableMemory(dispatchTable, sizeof(void*)))
			return nullptr;
		void* fn0 = dispatchTable[0];
		if (!fn0 || fn0 == s.rawGetDeviceProcAddr || IsSelfModuleCaller(fn0))
			return nullptr;
		HMODULE mod = nullptr;
		if (!GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(fn0), &mod) || !mod)
			return nullptr;
		auto candidate = reinterpret_cast<PFN_vkGetDeviceProcAddr>(fn0);
		// Sanity-probe with mandatory core device command vkDestroyDevice before trusting slot 0.
		if (!candidate(device, "vkDestroyDevice"))
			return nullptr;
		moduleOut = DescribeModuleOfAddress(fn0);
		return candidate;
	}

	bool IsInternalBridgeInstance(const VkInstanceCreateInfo* info) noexcept
	{
		if (!info || !info->pApplicationInfo)
			return false;
		const char* app = info->pApplicationInfo->pApplicationName;
		return app && std::strcmp(app, "dlssg-to-xefg-wmma") == 0;
	}

	bool IsTranslationLayerInstance(const VkInstanceCreateInfo* info) noexcept
	{
		if (!info || !info->pApplicationInfo)
			return false;
		const char* engine = info->pApplicationInfo->pEngineName;
		const char* app = info->pApplicationInfo->pApplicationName;
		return ContainsInsensitive(engine, "dxvk") || ContainsInsensitive(engine, "vkd3d") ||
		       ContainsInsensitive(app, "dxvk") || ContainsInsensitive(app, "vkd3d");
	}

	bool IsTranslationLayerCaller(const void* caller) noexcept
	{
		if (!caller)
			return false;
		HMODULE mod = nullptr;
		if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		        reinterpret_cast<LPCWSTR>(caller), &mod) || !mod)
			return false;
		wchar_t path[MAX_PATH]{};
		const DWORD len = GetModuleFileNameW(mod, path, MAX_PATH);
		if (!len || len >= MAX_PATH)
			return false;
		const wchar_t* leaf = wcsrchr(path, L'\\');
		leaf = leaf ? (leaf + 1) : path;
		return _wcsicmp(leaf, L"d3d12.dll") == 0 ||
		       _wcsicmp(leaf, L"d3d12core.dll") == 0 ||
		       _wcsicmp(leaf, L"dxgi.dll") == 0 ||
		       _wcsicmp(leaf, L"d3d11.dll") == 0 ||
		       _wcsicmp(leaf, L"d3d9.dll") == 0 ||
		       _wcsicmp(leaf, L"d3d8.dll") == 0 ||
		       ContainsInsensitiveW(leaf, L"vkd3d") ||
		       ContainsInsensitiveW(leaf, L"dxvk");
	}

	// XeFG's programs need Vulkan 1.3. A game that asks for less gets 1.3 when the loader has it: the physical device
	// decides what the device can use, the instance only has to allow it
	const VkInstanceCreateInfo* PrepareInstance(const VkInstanceCreateInfo* info, InstanceEdit& edit) noexcept
	{
		State& s = S();

		if (!info || !s.loaderGipa)
			return info;

		try
		{
			const uint32_t requested = RequestedVersion(info);

			if (requested >= xvk::kRequiredApiVersion)
				return info;

			auto enumerate = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
				s.loaderGipa(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
			uint32_t loaderVersion = VK_API_VERSION_1_0;

			if (!enumerate || enumerate(&loaderVersion) != VK_SUCCESS || loaderVersion < xvk::kRequiredApiVersion)
			{
				Log::Warn("Vulkan loader is older than 1.3, the game's instance stays at {}.{}",
					VK_API_VERSION_MAJOR(requested), VK_API_VERSION_MINOR(requested));
				return info;
			}

			edit.info = *info;

			if (info->pApplicationInfo)
				edit.application = *info->pApplicationInfo;
			else
				edit.application = { VK_STRUCTURE_TYPE_APPLICATION_INFO };

			edit.application.apiVersion = xvk::kRequiredApiVersion;
			edit.info.pApplicationInfo = &edit.application;

			Log::Info("Vulkan instance: the game asks for {}.{}, created as 1.3", VK_API_VERSION_MAJOR(requested),
				VK_API_VERSION_MINOR(requested));

			return &edit.info;
		}
		catch (...)
		{
			return info;
		}
	}

	bool IsKnownIcdName(const wchar_t* name) noexcept
	{
		if (!name)
			return false;
		const wchar_t* leaf = name;
		for (const wchar_t* p = name; *p; ++p)
		{
			if (*p == L'\\' || *p == L'/')
				leaf = p + 1;
		}
		return _wcsicmp(leaf, L"nvoglv64.dll") == 0 ||
		       _wcsicmp(leaf, L"amdvlk64.dll") == 0 ||
		       _wcsicmp(leaf, L"igvk64.dll") == 0 ||
		       _wcsicmp(leaf, L"xe_vk64.dll") == 0 ||
		       _wcsicmp(leaf, L"igxelpicd64.dll") == 0 ||
		       _wcsicmp(leaf, L"winevulkan.dll") == 0;
	}

	VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookIcdGetDeviceProcAddr(VkDevice device, const char* pName)
	{
		State& s = S();
		PFN_vkGetDeviceProcAddr next = s.icdGdpaTramp.load(std::memory_order_acquire);
		PFN_vkVoidFunction fn = next ? next(device, pName) : nullptr;
		if (fn && pName)
		{
			if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)
				s.capturedIcdCreateSwap.store(reinterpret_cast<void*>(fn), std::memory_order_release);
			else if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0)
				s.capturedIcdDestroySwap.store(reinterpret_cast<void*>(fn), std::memory_order_release);
			else if (std::strcmp(pName, "vkQueuePresentKHR") == 0)
				s.capturedIcdQueuePresent.store(reinterpret_cast<void*>(fn), std::memory_order_release);
		}
		return fn;
	}

	void TryHookIcdGdpaLocked(State& s, void* target) noexcept
	{
		if (!target || s.hookedIcdGdpa != nullptr)
			return;
		PFN_vkGetDeviceProcAddr tramp = nullptr;
		if (MH_CreateHook(target, reinterpret_cast<void*>(&HookIcdGetDeviceProcAddr),
		        reinterpret_cast<void**>(&tramp)) != MH_OK || !tramp)
			return;
		s.icdGdpaTramp.store(tramp, std::memory_order_release);
		if (MH_EnableHook(target) != MH_OK)
		{
			s.icdGdpaTramp.store(nullptr, std::memory_order_release);
			MH_RemoveHook(target);
			return;
		}
		s.hookedIcdGdpa = target;
	}

	VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookIcdGetInstanceProcAddr(VkInstance instance, const char* pName)
	{
		State& s = S();
		PFN_vkGetInstanceProcAddr next = s.icdGipaTramp.load(std::memory_order_acquire);
		PFN_vkVoidFunction fn = next ? next(instance, pName) : nullptr;
		if (fn && pName)
		{
			if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
			{
				if (!s.icdGdpaTramp.load(std::memory_order_acquire))
				{
					std::lock_guard lock(s.install);
					TryHookIcdGdpaLocked(s, reinterpret_cast<void*>(fn));
				}
			}
			else if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)
			{
				void* expected = nullptr;
				s.capturedIcdCreateSwap.compare_exchange_strong(expected, reinterpret_cast<void*>(fn), std::memory_order_acq_rel);
			}
			else if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0)
			{
				void* expected = nullptr;
				s.capturedIcdDestroySwap.compare_exchange_strong(expected, reinterpret_cast<void*>(fn), std::memory_order_acq_rel);
			}
			else if (std::strcmp(pName, "vkQueuePresentKHR") == 0)
			{
				void* expected = nullptr;
				s.capturedIcdQueuePresent.compare_exchange_strong(expected, reinterpret_cast<void*>(fn), std::memory_order_acq_rel);
			}
		}
		return fn;
	}

	// Attach a lightweight observer hook to the loaded Vulkan GPU ICD's vk_icdGetInstanceProcAddr so we capture
	// the ICD's real vkCreateSwapchainKHR / vkDestroySwapchainKHR / vkQueuePresentKHR pointers directly — sitting
	// downstream of RTSS, Steam Overlay, OptiScaler, and Streamline (sl.dlss_g).
	void TryHookLoadedIcd(State& s) noexcept
	{
		if (s.icdGipaTramp.load(std::memory_order_acquire))
			return;
		try
		{
			std::lock_guard lock(s.install);
			if (s.hookedIcdGipa != nullptr)
				return;

			constexpr const wchar_t* kIcdModules[] = {
				L"nvoglv64.dll",
				L"amdvlk64.dll",
				L"igvk64.dll",
				L"xe_vk64.dll",
				L"igxelpicd64.dll",
				L"winevulkan.dll",
			};

			for (const wchar_t* modName : kIcdModules)
			{
				HMODULE mod = GetModuleHandleW(modName);
				if (!mod)
					continue;
				void* target = reinterpret_cast<void*>(GetProcAddress(mod, "vk_icdGetInstanceProcAddr"));
				if (!target)
					continue;

				PFN_vkGetInstanceProcAddr tramp = nullptr;
				if (MH_CreateHook(target, reinterpret_cast<void*>(&HookIcdGetInstanceProcAddr),
				        reinterpret_cast<void**>(&tramp)) != MH_OK || !tramp)
					continue;

				s.icdGipaTramp.store(tramp, std::memory_order_release);
				if (MH_EnableHook(target) != MH_OK)
				{
					s.icdGipaTramp.store(nullptr, std::memory_order_release);
					MH_RemoveHook(target);
					continue;
				}

				s.hookedIcdGipa = target;
				Log::Info("Vulkan hooks: attached ICD proc capture on {} (vk_icdGetInstanceProcAddr)",
					DescribeModuleOfAddress(target));

				// Spec-safe probe with VK_NULL_HANDLE: if the ICD exposes vkGetDeviceProcAddr globally,
				// hook it immediately so even a single-instance game's first vkCreateDevice is captured.
				if (PFN_vkVoidFunction gdpaFn = tramp(VK_NULL_HANDLE, "vkGetDeviceProcAddr"))
					TryHookIcdGdpaLocked(s, reinterpret_cast<void*>(gdpaFn));
				return;
			}
		}
		catch (...)
		{
		}
	}

	void InstanceCreated(VkInstance instance, const VkInstanceCreateInfo* used) noexcept
	{
		try
		{
			State& s = S();
			std::lock_guard lock(s.mutex);

			s.instances.erase(
				std::remove_if(s.instances.begin(), s.instances.end(),
					[instance](const auto& entry) { return entry.first == instance; }),
				s.instances.end());
			s.ignoredInstances.erase(instance);

			if (s.instances.size() >= MaxInstances)
				s.instances.erase(s.instances.begin());

			s.instances.emplace_back(instance, RequestedVersion(used));
		}
		catch (...)
		{
		}
		TryHookLoadedIcd(S());
	}

	void InstanceDestroyed(VkInstance instance) noexcept
	{
		if (!instance)
			return;
		VulkanRuntime::AbandonInstance(instance);
		try
		{
			State& s = S();
			std::lock_guard lock(s.mutex);
			s.instances.erase(
				std::remove_if(s.instances.begin(), s.instances.end(),
					[instance](const auto& entry) { return entry.first == instance; }),
				s.instances.end());
			s.ignoredInstances.erase(instance);
			s.remixInstances.erase(instance);
			for (auto it = s.devices.begin(); it != s.devices.end(); )
			{
				if (it->second.instance == instance)
				{
					const VkDevice deadDev = it->first;
					for (auto sit = s.swapchainDevices.begin(); sit != s.swapchainDevices.end(); )
					{
						if (sit->second == deadDev)
							sit = s.swapchainDevices.erase(sit);
						else
							++sit;
					}
					it = s.devices.erase(it);
				}
				else
				{
					++it;
				}
			}
			if (s.antiLagInstance == instance)
			{
				const VkDevice deadDev = s.antiLagDevice;
				for (auto it = s.swapchainDevices.begin(); it != s.swapchainDevices.end(); )
				{
					if (it->second == deadDev)
						it = s.swapchainDevices.erase(it);
					else
						++it;
				}
				s.antiLagDevice = VK_NULL_HANDLE;
				s.antiLagInstance = VK_NULL_HANDLE;
				s.antiLagUpdateFn = nullptr;
				s.antiLagActive.store(false, std::memory_order_release);
				s.antiLagHasOpenFrame.store(false, std::memory_order_release);
				s.antiLagGenCount.store(0, std::memory_order_relaxed);
				s.antiLagPresentsInBatch.store(0, std::memory_order_relaxed);
				s.antiLagRests.store(false, std::memory_order_relaxed);
			}
		}
		catch (...)
		{
		}
	}

	// Capture a pre-existing VkInstance that was created before our hooks were installed (common in emulators like
	// Longshot that create VkInstance before loading version.dll/OptiScaler, then resolve vkCreateDevice via GIPA).
	// Stored with apiVersion == 0 so PrepareDevice validates Vulkan 1.3 support directly against the physical device.
	void TrackLateInstance(VkInstance instance, const void* caller) noexcept
	{
		if (!instance || IsInternalBridgeBypassed() || IsTranslationLayerCaller(caller) || IsSelfModuleCaller(caller))
			return;
		try
		{
			State& s = S();
			bool added = false;
			{
				std::lock_guard lock(s.mutex);
				if (s.ignoredInstances.count(instance) != 0)
					return;
				for (const auto& entry : s.instances)
				{
					if (entry.first == instance)
						return;
				}
				if (s.instances.size() >= MaxInstances)
					s.instances.erase(s.instances.begin());
				s.instances.emplace_back(instance, 0u);
				added = true;
			}
			if (added)
				Log::Info("Vulkan hooks: adopted pre-existing VkInstance {} via vkGetInstanceProcAddr",
					static_cast<const void*>(instance));
		}
		catch (...)
		{
		}
	}

	struct ReentryGuard
	{
		bool& flag;
		explicit ReentryGuard(bool& f) : flag(f) { flag = true; }
		~ReentryGuard() { flag = false; }
	};

	// RTX Remix is a DXVK that asks for DLSS Frame Generation itself, as a Vulkan game does: with RemixFrames its instance and device are prepared as those of
	// a game, where DXVK's others are left alone
	bool RemixFramesWanted() noexcept
	{
		wchar_t value[8]{};
		const DWORD length = GetEnvironmentVariableW(L"XEFG_REMIX_FRAMES", value, static_cast<DWORD>(std::size(value)));
		return length != 0u && length < std::size(value) ? value[0] == L'1' : Plugin::options.remixFrames.load(std::memory_order_relaxed);
	}

	bool RayQueryWave32Wanted() noexcept;
	void RemixInstance(VkInstance instance) noexcept;
	void RemixInstanceGone(VkInstance instance) noexcept;

	VkResult CreateInstanceImpl(PFN_vkCreateInstance next, const VkInstanceCreateInfo* info,
		const VkAllocationCallbacks* allocator, VkInstance* instance, const void* caller)
	{
		if (!next)
			return VK_ERROR_INITIALIZATION_FAILED;

		static thread_local bool inCreateInstance = false;
		if (inCreateInstance)
			return next(info, allocator, instance);

		ReentryGuard guard(inCreateInstance);

		State& s = S();
		const bool internalBridge = IsInternalBridgeBypassed() || IsInternalBridgeInstance(info) || IsSelfModuleCaller(caller);
		const bool remix = !internalBridge && s.enabled && VulkanHost::RemixRadeon::IsRemix(info) && RemixFramesWanted();
		if (internalBridge || (!remix && (IsTranslationLayerInstance(info) || IsTranslationLayerCaller(caller))))
		{
			if (internalBridge)
			{
				if (!s.selfSkipLogged.exchange(true, std::memory_order_relaxed))
					Log::Info("Vulkan hooks: bypassing internal D3D12->Vulkan WMMA bridge instance/device");
			}
			else if (!s.translationSkipLogged.exchange(true, std::memory_order_relaxed))
			{
				Log::Info("Vulkan hooks: skipping DXVK/VKD3D translation-layer instance/device (leaving D3D-on-Vulkan untouched)");
			}
			const VkResult result = next(info, allocator, instance);
			if (result == VK_SUCCESS && instance && *instance)
			{
				try
				{
					std::lock_guard lock(s.mutex);
					if (s.ignoredInstances.size() >= MaxInstances * 2)
						s.ignoredInstances.clear();
					s.ignoredInstances.insert(*instance);
				}
				catch (...)
				{
				}
				if (!internalBridge && s.enabled && VulkanHost::RemixRadeon::IsRemix(info) && RayQueryWave32Wanted())
					RemixInstance(*instance);
			}
			return result;
		}

		s.instanceCalls++;

		InstanceEdit edit;
		const VkInstanceCreateInfo* used = s.enabled ? PrepareInstance(info, edit) : info;

		VkResult result = next(used, allocator, instance);

		if (result != VK_SUCCESS && used != info)
		{
			Log::Warn("The loader refused the instance at 1.3 ({}), created as the game asked", static_cast<int>(result));
			used = info;
			result = next(info, allocator, instance);
		}

		if (result == VK_SUCCESS && instance && *instance)
			InstanceCreated(*instance, used);
		if (remix && result == VK_SUCCESS && instance && *instance)
		{
			try
			{
				std::lock_guard lock(s.mutex);
				s.remixInstances.insert(*instance);
			}
			catch (...)
			{
			}
			Log::Info("Vulkan RTX Remix: its instance and device are prepared for generated frames, as a Vulkan game's");
		}

		return result;
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateInstance(const VkInstanceCreateInfo* info,
		const VkAllocationCallbacks* allocator, VkInstance* instance)
	{
		return CreateInstanceImpl(S().createInstance, info, allocator, instance, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateInstanceViaGipa(const VkInstanceCreateInfo* info,
		const VkAllocationCallbacks* allocator, VkInstance* instance)
	{
		State& s = S();
		PFN_vkCreateInstance next = s.gipaCreateInstance.load(std::memory_order_acquire);
		return CreateInstanceImpl(next ? next : s.createInstance, info, allocator, instance, XEFG_RETURN_ADDRESS());
	}

	void DestroyInstanceImpl(State::DestroyInstanceFn next, VkInstance instance, const VkAllocationCallbacks* allocator)
	{
		static thread_local bool inDestroyInstance = false;
		if (inDestroyInstance)
		{
			if (next)
				next(instance, allocator);
			return;
		}

		ReentryGuard guard(inDestroyInstance);
		// Erase instance and wait for any in-flight vkEnumeratePhysicalDevices probes to finish
		// before calling vkDestroyInstance so probes can never use a destroyed VkInstance.
		{
			std::unique_lock lifecycleLock(S().instanceLifecycleMutex);
			InstanceDestroyed(instance);
		}
		RemixInstanceGone(instance);
		if (next)
			next(instance, allocator);
	}

	VKAPI_ATTR void VKAPI_CALL HookDestroyInstance(VkInstance instance, const VkAllocationCallbacks* allocator)
	{
		DestroyInstanceImpl(S().destroyInstance, instance, allocator);
	}

	VKAPI_ATTR void VKAPI_CALL HookDestroyInstanceViaGipa(VkInstance instance, const VkAllocationCallbacks* allocator)
	{
		State& s = S();
		State::DestroyInstanceFn next = s.gipaDestroyInstance.load(std::memory_order_acquire);
		DestroyInstanceImpl(next ? next : s.destroyInstance, instance, allocator);
	}


	// ------------------------------------------------------------------------------------------------ device

#ifndef VK_AMD_anti_lag
	constexpr VkStructureType kVkStructureTypePhysicalDeviceAntiLagFeaturesAMD = static_cast<VkStructureType>(1000476000);
	constexpr VkStructureType kVkStructureTypeAntiLagDataAMD = static_cast<VkStructureType>(1000476001);
	constexpr VkStructureType kVkStructureTypeAntiLagPresentationInfoAMD = static_cast<VkStructureType>(1000476002);
	enum VkAntiLagModeAMD
	{
		VK_ANTI_LAG_MODE_DRIVER_CONTROL_AMD = 0,
		VK_ANTI_LAG_MODE_ON_AMD = 1,
		VK_ANTI_LAG_MODE_OFF_AMD = 2,
	};
	enum VkAntiLagStageAMD
	{
		VK_ANTI_LAG_STAGE_INPUT_AMD = 0,
		VK_ANTI_LAG_STAGE_PRESENT_AMD = 1,
	};
	struct VkPhysicalDeviceAntiLagFeaturesAMD
	{
		VkStructureType sType;
		void* pNext;
		VkBool32 antiLag;
	};
	struct VkAntiLagPresentationInfoAMD
	{
		VkStructureType sType;
		void* pNext;
		VkAntiLagStageAMD stage;
		uint64_t frameIndex;
	};
	struct VkAntiLagDataAMD
	{
		VkStructureType sType;
		const void* pNext;
		VkAntiLagModeAMD mode;
		uint32_t maxFPS;
		const VkAntiLagPresentationInfoAMD* pPresentationInfo;
	};
	typedef void(VKAPI_PTR* PFN_vkAntiLagUpdateAMD)(VkDevice device, const VkAntiLagDataAMD* pData);
#else
	constexpr VkStructureType kVkStructureTypePhysicalDeviceAntiLagFeaturesAMD = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD;
	constexpr VkStructureType kVkStructureTypeAntiLagDataAMD = VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD;
	constexpr VkStructureType kVkStructureTypeAntiLagPresentationInfoAMD = VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD;
#endif

	constexpr VkStructureType kVkStructureTypeDeviceGroupDeviceCreateInfo = static_cast<VkStructureType>(1000070001);
	struct DeviceGroupDeviceCreateInfoHeader
	{
		VkStructureType sType;
		const void* pNext;
		uint32_t physicalDeviceCount;
		const VkPhysicalDevice* pPhysicalDevices;
	};

	struct DeviceEdit
	{
		VkDeviceCreateInfo info{};
		std::vector<const char*> extensions;
		VkPhysicalDeviceFeatures features10{};
		VkPhysicalDeviceTimelineSemaphoreFeatures timeline{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES };
		VkPhysicalDeviceSynchronization2Features sync2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES };
		VkPhysicalDeviceMaintenance4Features maintenance4{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES };
		VkPhysicalDeviceShaderIntegerDotProductFeatures dot{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES
		};
		VkPhysicalDeviceShaderFloat16Int8Features float16Int8{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES
		};
		VkPhysicalDeviceSubgroupSizeControlFeatures subgroupSizeControl{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES
		};
		VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
		};
		VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeExec{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, nullptr, VK_FALSE
		};
		VkPhysicalDeviceAntiLagFeaturesAMD antiLag{
			kVkStructureTypePhysicalDeviceAntiLagFeaturesAMD, nullptr, VK_FALSE
		};
		// ACO's kernels (AcoVulkan.h)
		VkPhysicalDeviceBufferDeviceAddressFeatures address{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
		VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR };
		VkPhysicalDevicePipelineBinaryFeaturesKHR binaries{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR };
		static constexpr VkStructureType kVkStructureTypePhysicalDevicePresentMeteringFeaturesNV =
			static_cast<VkStructureType>(1000613001);
		static constexpr VkStructureType kVkStructureTypeSetPresentConfigNV =
			static_cast<VkStructureType>(1000613000);
		struct VkPhysicalDevicePresentMeteringFeaturesNVCompat
		{
			VkStructureType sType;
			void* pNext;
			VkBool32 presentMetering;
		};
		struct VkSetPresentConfigNVCompat
		{
			VkStructureType sType;
			const void* pNext;
			uint32_t numFramesPerBatch;
			uint32_t presentConfigFeedback;
		};
		VkPhysicalDevicePresentMeteringFeaturesNVCompat presentMetering{
			kVkStructureTypePhysicalDevicePresentMeteringFeaturesNV, nullptr, VK_FALSE
		};

		VulkanHost::FeatureChain chain;
		VulkanHost::DeviceRecord record;

		// How many of the last entries of `extensions` are the tensor-core route's NVX or cooperative-matrix extensions
		// this edit added (none the game asked for itself): the part of the edit XeFG can do without
		size_t tensorAdded = 0;
		bool acoBinaries = false; // VK_KHR_pipeline_binary and VK_KHR_maintenance5 for record.aco, too

		// The device the driver takes without the NVX / cooperative-matrix extensions: XeFG's features and push descriptors
		// stay, the hardware matrix route doesn't exist and the SPIR-V programs run every layer
		void DropTensorExtensions()
		{
			extensions.resize(extensions.size() - std::min(tensorAdded, extensions.size()));
			tensorAdded = 0;
			record.tensorExtensions = false;
			record.coopMatrixExtensions = false;
			record.coopShaderInt8 = false;
			record.coopSubgroupSizeControl = false;
			record.coopComputeFullSubgroups = false;
			if (info.pNext == &coop)
				info.pNext = coop.pNext;
			info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
			info.ppEnabledExtensionNames = extensions.data();
		}

		void Raise(VkBool32& field)
		{
			// An already enabled field may belong to the borrowed tail: do not write it.
			if (field != VK_TRUE) field = VK_TRUE;
		}

	};

	std::unique_ptr<DeviceEdit> Refuse(VkPhysicalDevice physical, const char* code) noexcept
	{
		try
		{
			State& s = S();
			{
				std::lock_guard lock(s.mutex);
				s.lastRefusal = code;
				s.refused[physical] = code;
			}

			Log::Warn("Vulkan device {} left alone: {}", static_cast<const void*>(physical), VulkanPolicy::Describe(code));
		}
		catch (...)
		{
		}

		return nullptr;
	}

	bool ProbeInstanceHasPhysical(PFN_vkGetInstanceProcAddr gipaFn, VkInstance inst, VkPhysicalDevice target) noexcept
	{
		if (!gipaFn || !inst || !target)
			return false;
#ifdef _MSC_VER
		__try
		{
#endif
			auto enumerate = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
				gipaFn(inst, "vkEnumeratePhysicalDevices"));
			uint32_t count = 0;
			if (!enumerate || enumerate(inst, &count, nullptr) != VK_SUCCESS || !count || count > 64)
				return false;
			VkPhysicalDevice list[64]{};
			if (enumerate(inst, &count, list) != VK_SUCCESS)
				return false;
			const uint32_t n = count < 64u ? count : 64u;
			for (uint32_t i = 0; i < n; ++i)
				if (list[i] == target)
					return true;
			return false;
#ifdef _MSC_VER
		}
		__except (EXCEPTION_EXECUTE_HANDLER)
		{
			return false;
		}
#endif
	}

	bool IsPhysicalDeviceOf(State& s, const std::unordered_set<VkInstance>& instances, VkPhysicalDevice physical) noexcept
	{
		if (!physical || !s.loaderGipa)
			return false;
		std::shared_lock lifecycleLock(s.instanceLifecycleMutex);
		std::vector<VkInstance> some;
		{
			std::lock_guard lock(s.mutex);
			if (instances.empty())
				return false;
			some.assign(instances.begin(), instances.end());
		}
		for (VkInstance inst : some)
		{
			if (ProbeInstanceHasPhysical(s.loaderGipa, inst, physical))
				return true;
		}
		return false;
	}

	bool IsIgnoredPhysicalDevice(State& s, VkPhysicalDevice physical) noexcept
	{
		return IsPhysicalDeviceOf(s, s.ignoredInstances, physical);
	}

	// What XeFG's programs need from a device, and the game's device edited to have it. Null (the game's request goes
	// through as it is) when the device can't have it
	std::unique_ptr<DeviceEdit> PrepareDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* info, bool acoAllowed = true) noexcept
	{
		State& s = S();

		if (!physical || !info || !s.loaderGipa)
			return nullptr;

		try
		{
			auto edit = std::make_unique<DeviceEdit>();

			// The instance that enumerated this physical device and the API version it was created with
			uint32_t instanceVersion = 0;
			{
				std::shared_lock lifecycleLock(s.instanceLifecycleMutex);
				std::vector<std::pair<VkInstance, uint32_t>> known;
				{
					std::lock_guard lock(s.mutex);
					known.assign(s.instances.begin(), s.instances.end());
				}

				// Check newest live instances first so a stale probe instance can never shadow the active game instance
				for (auto it = known.rbegin(); it != known.rend(); ++it)
				{
					if (!ProbeInstanceHasPhysical(s.loaderGipa, it->first, physical))
						continue;
					edit->record.instance = it->first;
					instanceVersion = it->second;
					break;
				}
			}

			if (!edit->record.instance)
				return Refuse(physical, "instance_unknown");

			// instanceVersion == 0 means the VkInstance was created before our hooks loaded and adopted via GIPA.
			// Let the Vulkan 1.1+ function lookups and physical device 1.3 feature checks below validate it; if the
			// driver rejects the edited VkDeviceCreateInfo, CreateDeviceImpl falls back safely to the unedited request.
			if (instanceVersion != 0 && instanceVersion < xvk::kRequiredApiVersion)
				return Refuse(physical, "instance_api_version");

			const auto gipa = s.loaderGipa;
			const auto instance = edit->record.instance;

			auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gipa(instance, "vkGetPhysicalDeviceProperties2"));
			auto features2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(gipa(instance, "vkGetPhysicalDeviceFeatures2"));
			auto familiesFn = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
				gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
			auto extensionsFn = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
				gipa(instance, "vkEnumerateDeviceExtensionProperties"));

			if (!properties2 || !features2 || !familiesFn || !extensionsFn)
				return Refuse(physical, "instance_functions");

			VkPhysicalDeviceShaderIntegerDotProductProperties dotProps{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES
			};
			VkPhysicalDeviceVulkan11Properties v11Properties{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &dotProps
			};
			VkPhysicalDeviceDriverProperties driverProps{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &v11Properties
			};
			VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driverProps };
			properties2(physical, &properties);
			properties.properties.vendorID = VulkanPolicy::DriverVendor(static_cast<uint32_t>(driverProps.driverID), properties.properties.vendorID);

			edit->record.vendor = properties.properties.vendorID;
			edit->record.driverId = static_cast<uint32_t>(driverProps.driverID);

			if (properties.properties.apiVersion < xvk::kRequiredApiVersion)
				return Refuse(physical, "device_api_version");

			// XeFG's inverted depth motion splat reduces with wave min/max: subgroup arithmetic in compute shaders
			constexpr VkSubgroupFeatureFlags SubgroupOps = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;

			if (!(v11Properties.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
				(v11Properties.subgroupSupportedOperations & SubgroupOps) != SubgroupOps)
				return Refuse(physical, "subgroup_operations");

			// What the layer and the program set use
			DeviceEdit::VkPhysicalDevicePresentMeteringFeaturesNVCompat presentMeteringSupported{
				DeviceEdit::kVkStructureTypePhysicalDevicePresentMeteringFeaturesNV, nullptr, VK_FALSE
			};
			VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeExecSupported{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, &presentMeteringSupported, VK_FALSE
			};
			VkPhysicalDeviceAntiLagFeaturesAMD antiLagSupported{
				kVkStructureTypePhysicalDeviceAntiLagFeaturesAMD, &pipeExecSupported, VK_FALSE
			};
			VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopSupported{
				VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &antiLagSupported
			};
			// Of extensions: a driver without them leaves these as they are
			VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5Supported{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, &coopSupported, VK_FALSE };
			VkPhysicalDevicePipelineBinaryFeaturesKHR binariesSupported{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, &maintenance5Supported, VK_FALSE };
			const bool acoWanted = acoAllowed && xefg_wmma::AcoVulkanWanted();
			VkPhysicalDeviceVulkan13Features v13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
				acoWanted ? static_cast<void*>(&binariesSupported) : &coopSupported };
			VkPhysicalDeviceVulkan12Features v12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13 };
			VkPhysicalDeviceFeatures2 supported{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v12 };
			features2(physical, &supported);

			if (!v12.timelineSemaphore || !v13.synchronization2 || !v13.maintenance4 || !v13.shaderIntegerDotProduct ||
				!supported.features.shaderStorageImageExtendedFormats)
				return Refuse(physical, "device_features");

			edit->record.dotProductSigned8Accelerated = (dotProps.integerDotProduct8BitSignedAccelerated == VK_TRUE);
			edit->record.dotProductPacked4x8Accelerated = (dotProps.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);
			const auto dp4aTier = VulkanPolicy::ClassifyDotProductTier({
				true,
				edit->record.dotProductSigned8Accelerated,
				edit->record.dotProductPacked4x8Accelerated
			});
			Log::Info("Vulkan DP4a probe: tier={}, s8_accel={}, packed4x8_accel={}",
				VulkanPolicy::DotProductTierName(dp4aTier),
				edit->record.dotProductSigned8Accelerated ? 1 : 0,
				edit->record.dotProductPacked4x8Accelerated ? 1 : 0);

			uint32_t count = 0;
			extensionsFn(physical, nullptr, &count, nullptr);
			std::vector<VkExtensionProperties> available(count);
			extensionsFn(physical, nullptr, &count, available.data());

			for (const auto& extension : available)
			{
				if (!strcmp(extension.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
					edit->record.coopMatrixSpec = extension.specVersion;
			}

			// Intel GPUs are refused on Vulkan unless cooperative-matrix acceleration is available and allowed
			if (edit->record.vendor == 0x8086 &&
				(!edit->record.coopMatrixSpec || !coopSupported.cooperativeMatrix || !VulkanCoopMat::AllowIntelAdapter()))
				return Refuse(physical, "intel_adapter");

			auto offered = [&](const char* name)
				{
					return std::any_of(available.begin(), available.end(),
						[&](const VkExtensionProperties& extension) { return !strcmp(extension.extensionName, name); });
				};

			auto enabled = [&](const char* name)
				{
					for (uint32_t i = 0; i < info->enabledExtensionCount; ++i)
					{
						if (info->ppEnabledExtensionNames[i] && !strcmp(info->ppEnabledExtensionNames[i], name))
							return true;
					}

					return false;
				};

			if (!offered(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME))
				return Refuse(physical, "push_descriptor");

			// XeFG's dispatches are recorded into the game's own command buffers, so the family is the game's graphics one
			familiesFn(physical, &count, nullptr);
			std::vector<VkQueueFamilyProperties> families(count);
			familiesFn(physical, &count, families.data());

			bool family = false;

			for (uint32_t i = 0; i < info->queueCreateInfoCount && !family; ++i)
			{
				const auto& queue = info->pQueueCreateInfos[i];

				if (queue.queueFamilyIndex < families.size() &&
					(families[queue.queueFamilyIndex].queueFlags & VK_QUEUE_GRAPHICS_BIT))
				{
					edit->record.family = queue.queueFamilyIndex;
					family = true;
				}
			}

			if (!family)
				return Refuse(physical, "no_graphics_family");

			// Only push descriptors (plus optional tensor/coopmat extensions) are added to the extensions, nothing is taken away
			if (info->enabledExtensionCount)
				edit->extensions.assign(info->ppEnabledExtensionNames, info->ppEnabledExtensionNames + info->enabledExtensionCount);

			if (!enabled(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME))
				edit->extensions.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

			// The tensor-core route launches CUDA kernels in the game's command buffers (VK_NVX_binary_import) and gets the
			// handles of the images they read and write (VK_NVX_image_view_handle).
			if (edit->record.vendor == 0x10DE)
			{
				for (const auto& extension : available)
				{
					if (!strcmp(extension.extensionName, VK_NVX_BINARY_IMPORT_EXTENSION_NAME))
						edit->record.binaryImportSpec = extension.specVersion;

					if (!strcmp(extension.extensionName, VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME))
						edit->record.imageViewHandleSpec = extension.specVersion;
				}

				if (edit->record.binaryImportSpec && edit->record.imageViewHandleSpec && VulkanTensor::Wanted())
				{
					for (const char* name : { VK_NVX_BINARY_IMPORT_EXTENSION_NAME, VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME })
					{
						if (!enabled(name))
						{
							edit->extensions.push_back(name);
							edit->tensorAdded++;
						}
					}

					edit->record.tensorExtensions = true;
				}
			}

			// VK_KHR_cooperative_matrix for AMD RDNA3/RDNA4 (WMMA) and Intel Arc (XMX), or NVIDIA fallback when NVX is off.
			// Both WMMA and XMX shaders require SPIR-V Int8 (shaderInt8); subgroup size control is enabled when supported.
			const bool gpuShaderInt8 = (v12.shaderInt8 == VK_TRUE);
			const bool gpuSubgroupSizeControl = (v13.subgroupSizeControl == VK_TRUE);
			const bool gpuComputeFullSubgroups = (v13.computeFullSubgroups == VK_TRUE);
			const bool rdna2OptIn = []() noexcept -> bool {
				wchar_t buf[16]{};
				const DWORD len = GetEnvironmentVariableW(L"XEFG_RDNA2_COOPMAT", buf, static_cast<DWORD>(std::size(buf)));
				return (len > 0 && len < std::size(buf)) &&
					VulkanPolicy::ParseRdna2CoopMatOptIn(std::wstring_view(buf, len));
			}();
			const bool isRdna2Gpu = VulkanPolicy::ClassifyAmdArch(
				properties.properties.vendorID, properties.properties.deviceID,
				properties.properties.deviceName, false) == VulkanPolicy::AmdArch::Rdna2;
			const bool allowCoopMat = VulkanPolicy::AllowVulkanCoopMatrix(
				properties.properties.vendorID, properties.properties.deviceID, properties.properties.deviceName, rdna2OptIn);
			if (edit->record.coopMatrixSpec && coopSupported.cooperativeMatrix && !allowCoopMat)
			{
				Log::Info("Vulkan cooperative matrix skipped on AMD RDNA 2 ({}, 0x{:04X}): no hardware WMMA (driver emulation disabled; using native DP4a SPIR-V)",
					properties.properties.deviceName, properties.properties.deviceID);
			}
			else if (isRdna2Gpu && rdna2OptIn && (!edit->record.coopMatrixSpec || !coopSupported.cooperativeMatrix))
			{
				const char* drvTag = (driverProps.driverID == VK_DRIVER_ID_MESA_RADV) ? "radv"
				                   : (driverProps.driverID == VK_DRIVER_ID_AMD_PROPRIETARY) ? "amdvlk"
				                                                                            : "other";
				static std::atomic_flag sLoggedRdna2NoExt = ATOMIC_FLAG_INIT;
				if (!sLoggedRdna2NoExt.test_and_set(std::memory_order_acq_rel))
					Log::Info("coopmat_device \"rdna2_optin\":true,\"driver\":\"{}\",\"reason\":\"no_extension\"", drvTag);
			}
			const bool wantCoopMat = edit->record.coopMatrixSpec && coopSupported.cooperativeMatrix && gpuShaderInt8 &&
				allowCoopMat && VulkanCoopMat::Wanted() && !edit->record.tensorExtensions;

			if (wantCoopMat)
			{
				if (!enabled(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
				{
					edit->extensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
					edit->tensorAdded++;
				}
				if (properties.properties.apiVersion < VK_API_VERSION_1_3 &&
					(gpuSubgroupSizeControl || gpuComputeFullSubgroups) &&
					offered(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) &&
					!enabled(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME))
				{
					edit->extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
					edit->tensorAdded++;
				}

				edit->record.coopMatrixExtensions = true;
				// Opt-in native Vulkan ISA stats logging (XEFG_VK_ISA_STATS=1; OFF by default to keep pNext minimal)
				const bool optInIsaStats = []() noexcept -> bool {
					wchar_t buf[16]{};
					const DWORD len = GetEnvironmentVariableW(L"XEFG_VK_ISA_STATS", buf, static_cast<DWORD>(std::size(buf)));
					if (len == 0 || len >= std::size(buf))
						return false;
					std::wstring_view sv(buf, len);
					while (!sv.empty() && (sv.front() == L' ' || sv.front() == L'\t' || sv.front() == L'\r' || sv.front() == L'\n'))
						sv.remove_prefix(1);
					while (!sv.empty() && (sv.back() == L' ' || sv.back() == L'\t' || sv.back() == L'\r' || sv.back() == L'\n'))
						sv.remove_suffix(1);
					return sv == L"1" || sv == L"true" || sv == L"TRUE" || sv == L"on" || sv == L"ON";
				}();
				if (optInIsaStats && offered(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) &&
					pipeExecSupported.pipelineExecutableInfo == VK_TRUE)
				{
					const bool gamePipeExecExt = enabled(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
					const auto* gamePipeExecStruct = FindStruct<VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR>(
						info->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR);
					if (!gamePipeExecStruct)
					{
						if (!gamePipeExecExt)
							edit->extensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
						edit->record.pipelineExecutableProperties = true;
						Log::Info("Vulkan: opt-in VK_KHR_pipeline_executable_properties enabled (XEFG_VK_ISA_STATS=1)");
					}
					else if (gamePipeExecExt && gamePipeExecStruct->pipelineExecutableInfo == VK_TRUE)
					{
						edit->record.pipelineExecutableProperties = true;
						Log::Info("Vulkan: reusing game-enabled VK_KHR_pipeline_executable_properties (XEFG_VK_ISA_STATS=1)");
					}
				}
			}

			// Opt-in VK_AMD_anti_lag on AMD GPUs (OFF by default; requires GPU feature bit, single-GPU, and game not owning it).
			const bool gameAntiLagExt = enabled("VK_AMD_anti_lag");
			const bool gameAntiLagStruct =
				FindStruct<VkPhysicalDeviceAntiLagFeaturesAMD>(info->pNext, kVkStructureTypePhysicalDeviceAntiLagFeaturesAMD) != nullptr;
			const auto* devGroup =
				FindStruct<DeviceGroupDeviceCreateInfoHeader>(info->pNext, kVkStructureTypeDeviceGroupDeviceCreateInfo);
			const uint32_t devGroupCount = devGroup ? devGroup->physicalDeviceCount : 1u;
			edit->record.amdAntiLagGameEnabled = gameAntiLagExt || gameAntiLagStruct;
			const bool optInAntiLag = Plugin::options.vkAmdAntiLag.load(std::memory_order_relaxed);
			if (VulkanPolicy::CanEnableAmdAntiLag(optInAntiLag, edit->record.vendor, offered("VK_AMD_anti_lag"),
				antiLagSupported.antiLag == VK_TRUE, devGroupCount, gameAntiLagExt, gameAntiLagStruct))
			{
				edit->extensions.push_back("VK_AMD_anti_lag");
				edit->record.amdAntiLagEnabled = true;
				Log::Info("Vulkan: opt-in VK_AMD_anti_lag enabled on AMD GPU");
			}
			else if (optInAntiLag && edit->record.vendor == 0x1002u)
			{
				if (gameAntiLagExt || gameAntiLagStruct)
					Log::Info("Vulkan: VK_AMD_anti_lag already configured by game/OptiScaler; skipping duplicate Anti-Lag injection");
				else if (devGroupCount > 1u)
					Log::Info("Vulkan: skipping opt-in VK_AMD_anti_lag on multi-GPU device group (count={})", devGroupCount);
				else if (!antiLagSupported.antiLag)
					Log::Info("Vulkan: skipping opt-in VK_AMD_anti_lag (physical device antiLag feature bit is false)");
			}

			enum class VkPresentMeteringEnv : uint8_t { Auto = 0, Off = 1, On = 2 };
			const VkPresentMeteringEnv meteringEnv = []() noexcept -> VkPresentMeteringEnv {
				wchar_t buf[16]{};
				const DWORD len = GetEnvironmentVariableW(L"XEFG_VK_PRESENT_METERING", buf, static_cast<DWORD>(std::size(buf)));
				if (len == 0 || len >= std::size(buf))
					return VkPresentMeteringEnv::Auto;
				std::wstring_view sv(buf, len);
				while (!sv.empty() && (sv.front() == L' ' || sv.front() == L'\t' || sv.front() == L'\r' || sv.front() == L'\n'))
					sv.remove_prefix(1);
				while (!sv.empty() && (sv.back() == L' ' || sv.back() == L'\t' || sv.back() == L'\r' || sv.back() == L'\n'))
					sv.remove_suffix(1);
				if (sv == L"0" || _wcsicmp(sv.data(), L"off") == 0 || _wcsicmp(sv.data(), L"false") == 0 || _wcsicmp(sv.data(), L"no") == 0)
					return VkPresentMeteringEnv::Off;
				if (sv == L"1" || _wcsicmp(sv.data(), L"on") == 0 || _wcsicmp(sv.data(), L"true") == 0 || _wcsicmp(sv.data(), L"yes") == 0)
					return VkPresentMeteringEnv::On;
				return VkPresentMeteringEnv::Auto;
			}();

			const bool meteringExtOffered = offered("VK_NV_present_metering");
			const bool meteringExtGameEnabled = enabled("VK_NV_present_metering");
			Pacing::DriverCaps pacingCaps{};
			// Auto only on Blackwell+ (deviceID >= 0x2B00): RTX 20/30/40 may expose the extension, and turning the CPU
			// pacer off there is unproven. XEFG_VK_PRESENT_METERING=1 opts older GPUs in for A/B. The feature bit must
			// be reported, or enabling it fails vkCreateDevice with VK_ERROR_FEATURE_NOT_PRESENT.
			const bool isBlackwellOrNewer = (edit->record.vendor == 0x10DE && properties.properties.deviceID >= 0x2B00u);
			pacingCaps.vkPresentMetering = meteringExtOffered &&
				(presentMeteringSupported.presentMetering == VK_TRUE || meteringExtGameEnabled) &&
				(isBlackwellOrNewer || meteringEnv == VkPresentMeteringEnv::On);
			Pacing::UserSettings pacingUser{};
			pacingUser.disableVkPresentMetering = (meteringEnv == VkPresentMeteringEnv::Off);
			const auto vkPacingMode = Pacing::SelectPacingMode(
				Pacing::PacingRoute::Vulkan, edit->record.vendor, Pacing::GpuArch::Unknown,
				2u, /*vsync=*/false, pacingCaps, pacingUser);

			if (vkPacingMode == Pacing::PacingMode::VkPresentMetering)
			{
				if (!meteringExtGameEnabled)
					edit->extensions.push_back("VK_NV_present_metering");
				edit->record.vkPresentMetering = true;
				edit->record.hwPacing = true;
				Log::Info("vk_present_metering \"state\":\"on\",\"source\":\"{}\"",
					meteringExtGameEnabled ? "game" : "injected");
			}
			else if (meteringEnv == VkPresentMeteringEnv::Off && edit->record.vendor == Pacing::kVendorNvidia)
			{
				Log::Info("vk_present_metering \"state\":\"off\",\"reason\":\"env_disabled\"");
			}
			else if (meteringEnv == VkPresentMeteringEnv::On)
			{
				Log::Info("vk_present_metering \"state\":\"off\",\"reason\":\"unsupported\"");
			}

			// ACO's kernels for the U-Net: off by default, and then the game's request is what it was
			if (!acoAllowed)
				edit->record.acoReason = "refused";
			else
			{
				constexpr auto kVulkan14Features = static_cast<VkStructureType>(55);
				VulkanPolicy::AcoOnVulkanInput aco;
				aco.test = properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && xefg_wmma::AcoVulkanTest();
				aco.amdDriver = edit->record.vendor == 0x1002 && driverProps.driverID == VK_DRIVER_ID_AMD_PROPRIETARY;
				aco.matrixCard = allowCoopMat && !isRdna2Gpu;
				aco.extensions = offered(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME) && offered(VK_KHR_MAINTENANCE_5_EXTENSION_NAME) &&
					binariesSupported.pipelineBinaries == VK_TRUE && maintenance5Supported.maintenance5 == VK_TRUE;
				aco.address = v12.bufferDeviceAddress == VK_TRUE;
				aco.wave32 = gpuSubgroupSizeControl;
				// Two requests that don't go with what would be added
				aco.gameOwns = enabled("VK_EXT_buffer_device_address") || FindStruct<VkBaseInStructure>(info->pNext, kVulkan14Features) != nullptr;
				edit->record.acoReason = VulkanPolicy::AcoOnVulkan(aco, acoWanted);
				edit->record.aco = edit->record.acoReason[0] == '\0';
				if (edit->record.aco && !aco.test)
				{
					for (const char* name : { VK_KHR_MAINTENANCE_5_EXTENSION_NAME, VK_KHR_PIPELINE_BINARY_EXTENSION_NAME })
						if (!enabled(name))
							edit->extensions.push_back(name);
				}
				edit->acoBinaries = edit->record.aco && !aco.test;
				if (acoWanted)
					Log::Info("aco_unet_vulkan \"state\":\"{}\",\"reason\":\"{}\"", edit->record.aco ? "device" : "not_on_device", edit->record.acoReason);
			}

			edit->info = *info;
			edit->info.enabledExtensionCount = static_cast<uint32_t>(edit->extensions.size());
			edit->info.ppEnabledExtensionNames = edit->extensions.data();

			// Features: raise bits in an owned copy of the game's chain (never in its const storage); the individual structures it doesn't pass are added in front of the chain. A request that
			// holds a Vulkan 1.2 or 1.3 features structure must not also hold the single feature structures it covers
			const bool wantSubgroupControl = (gpuSubgroupSizeControl || gpuComputeFullSubgroups) &&
				(properties.properties.apiVersion >= VK_API_VERSION_1_3 ||
				 enabled(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME));
			if (!edit->chain.Copy(info->pNext, wantCoopMat, wantSubgroupControl, edit->record.aco))
				return edit->record.aco ? PrepareDevice(physical, info, false) : Refuse(physical, "feature_chain_unsupported");
			const void* chain = edit->chain.Head();

			if (auto* f2 = FindStruct<VkPhysicalDeviceFeatures2>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2))
			{
				edit->Raise(f2->features.shaderStorageImageExtendedFormats);
				edit->record.storageImageExtendedFormats = true;
				if (supported.features.shaderStorageImageReadWithoutFormat)
					edit->Raise(f2->features.shaderStorageImageReadWithoutFormat);
				if (supported.features.shaderStorageImageWriteWithoutFormat)
				{
					edit->Raise(f2->features.shaderStorageImageWriteWithoutFormat);
					edit->record.storageImageWriteWithoutFormat = true;
				}
				if (supported.features.shaderInt16)
				{
					edit->Raise(f2->features.shaderInt16);
					edit->record.shaderInt16 = true;
				}
			}
			else
			{
				if (info->pEnabledFeatures)
					edit->features10 = *info->pEnabledFeatures;

				edit->features10.shaderStorageImageExtendedFormats = VK_TRUE;
				edit->record.storageImageExtendedFormats = true;
				if (supported.features.shaderStorageImageReadWithoutFormat)
					edit->features10.shaderStorageImageReadWithoutFormat = VK_TRUE;
				if (supported.features.shaderStorageImageWriteWithoutFormat)
				{
					edit->features10.shaderStorageImageWriteWithoutFormat = VK_TRUE;
					edit->record.storageImageWriteWithoutFormat = true;
				}
				if (supported.features.shaderInt16)
				{
					edit->features10.shaderInt16 = VK_TRUE;
					edit->record.shaderInt16 = true;
				}
				edit->info.pEnabledFeatures = &edit->features10;
			}

			void* head = const_cast<void*>(chain);

			auto prepend = [&head](auto& structure)
				{
					structure.pNext = head;
					head = &structure;
				};

			if (auto* f12 = FindStruct<VkPhysicalDeviceVulkan12Features>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES))
			{
				edit->Raise(f12->timelineSemaphore);
				if (wantCoopMat && gpuShaderInt8)
				{
					edit->Raise(f12->shaderInt8);
					edit->record.coopShaderInt8 = true;
				}
			}
			else
			{
				if (auto* t = FindStruct<VkPhysicalDeviceTimelineSemaphoreFeatures>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES))
					edit->Raise(t->timelineSemaphore);
				else
				{
					edit->timeline.timelineSemaphore = VK_TRUE;
					prepend(edit->timeline);
				}

				if (wantCoopMat && gpuShaderInt8)
				{
					if (auto* f16i8 = FindStruct<VkPhysicalDeviceShaderFloat16Int8Features>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES))
						edit->Raise(f16i8->shaderInt8);
					else
					{
						edit->float16Int8.shaderInt8 = VK_TRUE;
						prepend(edit->float16Int8);
					}
					edit->record.coopShaderInt8 = true;
				}
			}

			if (auto* f13 = FindStruct<VkPhysicalDeviceVulkan13Features>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES))
			{
				edit->Raise(f13->synchronization2);
				edit->Raise(f13->maintenance4);
				edit->Raise(f13->shaderIntegerDotProduct);
				if (wantCoopMat || wantSubgroupControl)
				{
					if (gpuSubgroupSizeControl)
					{
						edit->Raise(f13->subgroupSizeControl);
						edit->record.coopSubgroupSizeControl = true;
					}
					if (gpuComputeFullSubgroups)
					{
						edit->Raise(f13->computeFullSubgroups);
						edit->record.coopComputeFullSubgroups = true;
					}
				}
			}
			else
			{
				if (auto* sync = FindStruct<VkPhysicalDeviceSynchronization2Features>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES))
					edit->Raise(sync->synchronization2);
				else
				{
					edit->sync2.synchronization2 = VK_TRUE;
					prepend(edit->sync2);
				}

				if (auto* m = FindStruct<VkPhysicalDeviceMaintenance4Features>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES))
					edit->Raise(m->maintenance4);
				else
				{
					edit->maintenance4.maintenance4 = VK_TRUE;
					prepend(edit->maintenance4);
				}

				if (auto* d = FindStruct<VkPhysicalDeviceShaderIntegerDotProductFeatures>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES))
					edit->Raise(d->shaderIntegerDotProduct);
				else
				{
					edit->dot.shaderIntegerDotProduct = VK_TRUE;
					prepend(edit->dot);
				}

				if ((wantCoopMat || wantSubgroupControl) && (gpuSubgroupSizeControl || gpuComputeFullSubgroups))
				{
					if (auto* ssc = FindStruct<VkPhysicalDeviceSubgroupSizeControlFeatures>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES))
					{
						if (gpuSubgroupSizeControl)
						{
							edit->Raise(ssc->subgroupSizeControl);
							edit->record.coopSubgroupSizeControl = true;
						}
						if (gpuComputeFullSubgroups)
						{
							edit->Raise(ssc->computeFullSubgroups);
							edit->record.coopComputeFullSubgroups = true;
						}
					}
					else
					{
						if (gpuSubgroupSizeControl)
						{
							edit->subgroupSizeControl.subgroupSizeControl = VK_TRUE;
							edit->record.coopSubgroupSizeControl = true;
						}
						if (gpuComputeFullSubgroups)
						{
							edit->subgroupSizeControl.computeFullSubgroups = VK_TRUE;
							edit->record.coopComputeFullSubgroups = true;
						}
						prepend(edit->subgroupSizeControl);
					}
				}
			}

			if (edit->record.coopMatrixExtensions)
			{
				if (auto* existingCoop = FindStruct<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR))
					edit->Raise(existingCoop->cooperativeMatrix);
				else
				{
					edit->coop.cooperativeMatrix = VK_TRUE;
					prepend(edit->coop);
				}
			}

			if (edit->record.pipelineExecutableProperties &&
				!FindStruct<VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR>(
					chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR))
			{
				edit->pipeExec.pipelineExecutableInfo = VK_TRUE;
				prepend(edit->pipeExec);
			}

			if (edit->record.amdAntiLagEnabled &&
				!FindStruct<VkPhysicalDeviceAntiLagFeaturesAMD>(chain, kVkStructureTypePhysicalDeviceAntiLagFeaturesAMD))
			{
				edit->antiLag.antiLag = VK_TRUE;
				prepend(edit->antiLag);
			}

			if (edit->record.vkPresentMetering)
			{
				if (auto* existingMeter = FindStruct<DeviceEdit::VkPhysicalDevicePresentMeteringFeaturesNVCompat>(
						chain, DeviceEdit::kVkStructureTypePhysicalDevicePresentMeteringFeaturesNV))
				{
					edit->Raise(existingMeter->presentMetering);
				}
				else
				{
					edit->presentMetering.presentMetering = VK_TRUE;
					prepend(edit->presentMetering);
				}
			}

			if (edit->record.aco)
			{
				if (auto* f12 = FindStruct<VkPhysicalDeviceVulkan12Features>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES))
					edit->Raise(f12->bufferDeviceAddress);
				else if (auto* a = FindStruct<VkPhysicalDeviceBufferDeviceAddressFeatures>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES))
					edit->Raise(a->bufferDeviceAddress);
				else
				{
					edit->address.bufferDeviceAddress = VK_TRUE;
					prepend(edit->address);
				}
			}
			if (edit->acoBinaries)
			{
				if (auto* m = FindStruct<VkPhysicalDeviceMaintenance5FeaturesKHR>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR))
					edit->Raise(m->maintenance5);
				else
				{
					edit->maintenance5.maintenance5 = VK_TRUE;
					prepend(edit->maintenance5);
				}
				if (auto* b = FindStruct<VkPhysicalDevicePipelineBinaryFeaturesKHR>(chain, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR))
					edit->Raise(b->pipelineBinaries);
				else
				{
					edit->binaries.pipelineBinaries = VK_TRUE;
					prepend(edit->binaries);
				}
			}

			edit->info.pNext = head;
			edit->record.physical = physical;
			edit->record.gipa = gipa;

			return edit;
		}
		catch (...)
		{
			return Refuse(physical, "prepare_exception");
		}
	}

	// ---- Ray queries 32 lanes wide (RayQueryWave32.h): the game's compute pipelines, on the first device that is prepared
	struct RayQueries
	{
		VulkanHost::RayQueryWave32::Device device;
		std::atomic<VkDevice> of{ VK_NULL_HANDLE };
		VkPhysicalDevice physical = VK_NULL_HANDLE; // that it was found out for
		std::atomic<PFN_vkDestroyPipeline> destroy{ nullptr };
		void* hooked[3]{};
		std::atomic<PFN_vkCreateShaderModule> createModule{ nullptr };
		std::atomic<PFN_vkDestroyShaderModule> destroyModule{ nullptr };
		std::atomic<PFN_vkCreateComputePipelines> createPipelines{ nullptr };
		std::atomic_bool active[3]{};
		std::atomic<uint32_t> told{ 0u };
	};
	RayQueries& Rays()
	{
		static RayQueries r;
		return r;
	}

	bool RayQueryWave32Wanted() noexcept
	{
		wchar_t value[8]{};
		const DWORD length = GetEnvironmentVariableW(L"XEFG_VK_RT_WAVE32", value, static_cast<DWORD>(std::size(value)));
		return length != 0u && length < std::size(value) ? value[0] == L'1' : Plugin::options.vkRayQueryWave32.load(std::memory_order_relaxed);
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks* allocator, VkShaderModule* module)
	{
		RayQueries& r = Rays();
		const VkResult result = r.createModule.load(std::memory_order_acquire)(device, info, allocator, module);
		if (result == VK_SUCCESS && info && module && device == r.of.load(std::memory_order_acquire))
			try
			{
				r.device.Made(*module, *info);
			}
			catch (...)
			{
			}
		return result;
	}
	VKAPI_ATTR void VKAPI_CALL HookDestroyShaderModule(VkDevice device, VkShaderModule module, const VkAllocationCallbacks* allocator)
	{
		RayQueries& r = Rays();
		if (device == r.of.load(std::memory_order_acquire))
			r.device.Gone(module);
		r.destroyModule.load(std::memory_order_acquire)(device, module, allocator);
	}
	VKAPI_ATTR VkResult VKAPI_CALL HookCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* infos,
		const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
	{
		RayQueries& r = Rays();
		const auto next = r.createPipelines.load(std::memory_order_acquire);
		if (device != r.of.load(std::memory_order_acquire))
			return next(device, cache, count, infos, allocator, pipelines);
		VkResult result = VK_SUCCESS;
		try
		{
			result = r.device.Create(next, r.destroy.load(std::memory_order_acquire), device, cache, count, infos, allocator, pipelines);
		}
		catch (...) // out of memory, before anything was asked of the driver
		{
			return next(device, cache, count, infos, allocator, pipelines);
		}
		if (const uint32_t changed = r.device.Changed(), refused = r.device.Refused(); changed + refused != 0u && r.told.exchange(changed + refused) == 0u)
			Log::Info("Vulkan {}: {}", r.device.OfRemix() ? "RTX Remix, the shader for sparse rendering" : "ray queries, the first compute shader",
				changed != 0u ? "runs 32 lanes wide" : r.device.OfRemix() ? "wasn't made, the driver refused 32 lanes" : "stays as it is, the driver refused 32 lanes");
		return result;
	}

	// The card and what the device was made with. False: nothing to hook
	bool StartRayQueries(const VulkanHost::DeviceRecord& record, VkDevice device, PFN_vkGetDeviceProcAddr gdpa)
	{
		if (!RayQueryWave32Wanted() || Rays().of.load(std::memory_order_relaxed) != VK_NULL_HANDLE || !record.gipa || !gdpa)
			return false;
		const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(record.gipa(record.instance, "vkGetPhysicalDeviceProperties2"));
		if (!properties)
			return false;
		VkPhysicalDeviceSubgroupSizeControlProperties sizes{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
		VkPhysicalDeviceProperties2 all{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sizes };
		properties(record.physical, &all);
		VulkanHost::RayQueryWave32::Card card;
		card.vendor = record.vendor;
		card.least = sizes.minSubgroupSize;
		card.most = sizes.maxSubgroupSize;
		card.mostSubgroups = sizes.maxComputeWorkgroupSubgroups;
		card.compute = (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u;
		card.sizes = record.coopSubgroupSizeControl;
		card.full = record.coopComputeFullSubgroups;
		const bool can = VulkanHost::RayQueryWave32::Can(card);
		Log::Info("Vulkan ray queries, 32 lanes: {} (vendor {:#06x}, {} to {} lanes, asked for in compute: {})", can ? "on" : "not on this card", card.vendor, card.least, card.most, card.compute);
		if (!can)
			return false;
		RayQueries& r = Rays();
		r.device.Start(card);
		r.physical = record.physical;
		r.destroy.store(reinterpret_cast<PFN_vkDestroyPipeline>(gdpa(device, "vkDestroyPipeline")), std::memory_order_release);
		return r.destroy.load(std::memory_order_relaxed) != nullptr;
	}

	// ---- Games with RTX Remix on Radeon (RemixRadeon.h). Their instance and device are skipped as DXVK's are, but for this
	struct RemixGames
	{
		std::mutex mutex; // for what isn't atomic, never while calling out
		std::set<VkInstance> instances;
		std::map<VkPhysicalDevice, VulkanHost::RemixRadeon::Adapter> cards;
		std::set<VkPhysicalDevice> told; // the game was told 32 lanes
		PFN_vkGetPhysicalDeviceFeatures2 features = nullptr;
		PFN_vkEnumerateDeviceExtensionProperties extensions = nullptr;
		PFN_vkGetPhysicalDeviceFormatProperties formats = nullptr;
		PFN_vkGetPhysicalDeviceImageFormatProperties2 images = nullptr;
		std::atomic_bool any{ false };
		std::atomic<PFN_vkGetPhysicalDeviceProperties2> properties{ nullptr };

		// The newest device. The rest is written before it
		std::atomic<VkDevice> device{ VK_NULL_HANDLE };
		VkPhysicalDevice physical = VK_NULL_HANDLE;
		bool wide = false;
		std::atomic<PFN_vkCreateImage> createImage{ nullptr };
		std::atomic_bool textures{ false };
	};
	RemixGames& Remix()
	{
		static RemixGames r;
		return r;
	}

	void RemixInstance(VkInstance instance) noexcept
	{
		try
		{
			const auto gipa = S().loaderGipa;
			if (!gipa)
				return;
			const auto features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(gipa(instance, "vkGetPhysicalDeviceFeatures2"));
			const auto extensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(gipa(instance, "vkEnumerateDeviceExtensionProperties"));
			const auto formats = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(gipa(instance, "vkGetPhysicalDeviceFormatProperties"));
			const auto images = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(gipa(instance, "vkGetPhysicalDeviceImageFormatProperties2"));
			if (!features || !extensions || !formats || !images) // an instance older than Vulkan 1.1
				return;
			RemixGames& r = Remix();
			std::lock_guard lock(r.mutex);
			r.features = features, r.extensions = extensions, r.formats = formats, r.images = images;
			r.instances.insert(instance);
			r.any.store(true, std::memory_order_release);
		}
		catch (...)
		{
		}
	}
	void RemixInstanceGone(VkInstance instance) noexcept
	{
		RemixGames& r = Remix();
		if (!r.any.load(std::memory_order_acquire))
			return;
		std::lock_guard lock(r.mutex);
		if (r.instances.erase(instance) == 0u)
			return;
		if (!r.instances.empty()) // what another one was told has to be kept, and its cards have handles of their own
			return;
		r.cards.clear();
		r.told.clear();
		r.any.store(false, std::memory_order_release);
	}
	bool OfRemix(VkInstance instance) noexcept
	{
		RemixGames& r = Remix();
		if (!instance || !r.any.load(std::memory_order_acquire))
			return false;
		std::lock_guard lock(r.mutex);
		return r.instances.count(instance) != 0u;
	}

	VKAPI_ATTR void VKAPI_CALL HookRemixProperties2(VkPhysicalDevice physical, VkPhysicalDeviceProperties2* answer)
	{
		RemixGames& r = Remix();
		const auto next = r.properties.load(std::memory_order_acquire);
		next(physical, answer);
		if (!answer || !answer->pNext)
			return;
		try
		{
			VulkanHost::RemixRadeon::Adapter card;
			PFN_vkGetPhysicalDeviceFeatures2 features = nullptr;
			PFN_vkEnumerateDeviceExtensionProperties extensions = nullptr;
			bool known = false;
			{
				std::lock_guard lock(r.mutex);
				features = r.features, extensions = r.extensions;
				if (const auto it = r.cards.find(physical); it != r.cards.end())
					card = it->second, known = true;
			}
			if (!known)
			{
				card = VulkanHost::RemixRadeon::Ask(next, features, extensions, physical);
				std::lock_guard lock(r.mutex);
				r.cards[physical] = card;
			}
			if (!VulkanHost::RemixRadeon::Can(card))
			{
				if (!known)
					Log::Info("Vulkan RTX Remix: nothing to change on this card ({} lanes, {} to {} can be asked for)", card.lanes, card.card.least, card.card.most);
				return;
			}
			bool first = false;
			{
				std::lock_guard lock(r.mutex);
				first = r.told.insert(physical).second; // before the game can read it: its device has to keep it
			}
			if (VulkanHost::RemixRadeon::Say32(answer->pNext) && first)
				Log::Info("Vulkan RTX Remix: the game is told 32 lanes in place of {}, for its sparse rendering", card.lanes);
		}
		catch (...)
		{
		}
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookRemixCreateImage(VkDevice device, const VkImageCreateInfo* info, const VkAllocationCallbacks* allocator, VkImage* image)
	{
		RemixGames& r = Remix();
		const auto next = r.createImage.load(std::memory_order_acquire);
		if (info && device == r.device.load(std::memory_order_acquire) && VulkanHost::RemixRadeon::LacksColor(*info, r.formats, r.images, r.physical))
		{
			VkImageCreateInfo drawn = *info;
			drawn.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
			if (next(device, &drawn, allocator, image) == VK_SUCCESS)
			{
				if (!r.textures.exchange(true, std::memory_order_relaxed))
					Log::Info("Vulkan RTX Remix: the textures' smaller sizes can be drawn to (the first one is {}x{}, format {})", info->extent.width, info->extent.height,
						static_cast<int>(info->format));
				return VK_SUCCESS;
			}
		}
		return next(device, info, allocator, image);
	}

	template <class Next> VkResult RemixDevice(const Next& next, VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks* allocator, VkDevice* device)
	{
		RemixGames& r = Remix();
		VulkanHost::RemixRadeon::Adapter card;
		bool told = false;
		if (r.any.load(std::memory_order_acquire))
		{
			std::lock_guard lock(r.mutex);
			if (const auto it = r.cards.find(physical); it != r.cards.end())
				card = it->second, told = r.told.count(physical) != 0u;
		}
		if (card.lanes != 64u || !info || !device)
			return next(physical, info, allocator, device);
		VulkanHost::RemixRadeon::Request request;
		bool wide = false;
		try
		{
			wide = told && request.Make(*info, card);
		}
		catch (...)
		{
		}
		VkResult result = next(physical, wide ? &request.Info() : info, allocator, device);
		if (result != VK_SUCCESS && wide)
		{
			wide = false;
			result = next(physical, info, allocator, device);
		}
		if (result != VK_SUCCESS)
			return result;
		if (told && !wide)
			Log::Warn("Vulkan RTX Remix: the device can't be asked for 32 lanes, but the game counts on them. Turn the setting for ray queries off if the picture is wrong");
		r.device.store(VK_NULL_HANDLE, std::memory_order_release);
		r.physical = physical;
		r.wide = wide;
		if (wide)
		{
			Rays().device.Start(card.card, true);
			Rays().of.store(*device, std::memory_order_release);
		}
		r.device.store(*device, std::memory_order_release);
		return result;
	}

	// In the place of what the driver has for this name. Null: that one
	PFN_vkVoidFunction RemixFunction(PFN_vkGetDeviceProcAddr next, VkDevice device, const char* name, PFN_vkVoidFunction fn) noexcept
	{
		RemixGames& m = Remix();
		if (m.device.load(std::memory_order_acquire) != device)
			return nullptr;
		RayQueries& r = Rays();
		const auto take = [fn](auto& to, auto own) {
			if (fn != reinterpret_cast<PFN_vkVoidFunction>(own))
				to.store(reinterpret_cast<decltype(own)>(fn), std::memory_order_release);
			return reinterpret_cast<PFN_vkVoidFunction>(own);
		};
		if (std::strcmp(name, "vkCreateImage") == 0)
			return take(m.createImage, &HookRemixCreateImage);
		if (!m.wide)
			return nullptr;
		if (std::strcmp(name, "vkCreateShaderModule") == 0)
			return take(r.createModule, &HookCreateShaderModule);
		if (std::strcmp(name, "vkDestroyShaderModule") == 0)
			return take(r.destroyModule, &HookDestroyShaderModule);
		if (std::strcmp(name, "vkCreateComputePipelines") == 0)
		{
			r.destroy.store(reinterpret_cast<PFN_vkDestroyPipeline>(next(device, "vkDestroyPipeline")), std::memory_order_release);
			return take(r.createPipelines, &HookCreateComputePipelines);
		}
		return nullptr;
	}

	void InstallDeviceLevelHooks(State& s, const VulkanHost::DeviceRecord& record, VkDevice device) noexcept;

	void DeviceCreated(const DeviceEdit& edit, VkDevice device) noexcept
	{
		try
		{
			State& s = S();
			{
				std::lock_guard lock(s.mutex);

				if (s.devices.size() >= MaxDevices)
					s.devices.clear();

				s.devices[device] = edit.record;
				s.refused.erase(edit.record.physical);
				if (edit.record.amdAntiLagEnabled && !edit.record.amdAntiLagGameEnabled && edit.record.gipa && edit.record.instance)
				{
					if (const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
						edit.record.gipa(edit.record.instance, "vkGetDeviceProcAddr")))
					{
						if (void* fn = reinterpret_cast<void*>(gdpa(device, "vkAntiLagUpdateAMD")))
						{
							s.antiLagDevice = device;
							s.antiLagInstance = edit.record.instance;
							s.antiLagVendor = edit.record.vendor;
							s.antiLagDriver = edit.record.driverId;
							s.antiLagGameOwned = false;
							s.antiLagUpdateFn = fn;
						}
					}
				}
			}

			if (edit.record.vkPresentMetering)
				s.vkPresentMeteringActive.store(true, std::memory_order_release);
			if (edit.record.hwPacing)
				s.hwPacingActive.store(true, std::memory_order_release);

			InstallDeviceLevelHooks(s, edit.record, device);
			// A game that makes its device again: the driver's functions are the same ones, and hooked already
			if (RayQueries& r = Rays(); r.of.load(std::memory_order_acquire) != VK_NULL_HANDLE && r.physical == edit.record.physical)
				r.of.store(device, std::memory_order_release);

			s.prepared++;
			Log::Info("Vulkan device {} prepared for XeFG: graphics family {}, vendor {:#06x}{}{}{}",
				static_cast<const void*>(device), edit.record.family, edit.record.vendor,
				edit.record.tensorExtensions ? ", tensor-core extensions enabled"
				: edit.record.vendor == 0x10DE ? (edit.record.binaryImportSpec && edit.record.imageViewHandleSpec
					? ", tensor-core extensions not enabled (XEFG_TENSOR_CORES is off or the driver refused them)"
					: ", the driver doesn't offer the tensor-core extensions")
				: "",
				edit.record.coopMatrixExtensions ? ", VK_KHR_cooperative_matrix enabled" : "",
				edit.record.hwPacing ? ", hardware pacing detected (CPU present pacer auto-bypassed)" : "");
		}
		catch (...)
		{
		}
	}

	// For OpenRR in Vulkan games (src/rr/OpenRrVk.h): the game's instance, also RTX Remix's. None: it isn't wanted, or this is no device of the game's
	open_rr::VulkanGame GameOf(State& s, VkPhysicalDevice physical) noexcept
	{
		open_rr::VulkanGame game;
		if (!s.enabled || !open_rr::WantsVulkan() || !physical || !s.loaderGipa)
			return game;
		try
		{
			std::shared_lock lifecycleLock(s.instanceLifecycleMutex);
			std::vector<std::pair<VkInstance, uint32_t>> known;
			{
				RemixGames& r = Remix();
				std::lock_guard lock(r.mutex);
				for (const VkInstance instance : r.instances)
					known.emplace_back(instance, 0u);
			}
			{
				std::lock_guard lock(s.mutex);
				known.insert(known.end(), s.instances.begin(), s.instances.end());
			}
			for (auto it = known.rbegin(); it != known.rend(); ++it)
				if (ProbeInstanceHasPhysical(s.loaderGipa, it->first, physical))
				{
					game = { it->first, it->second, s.loaderGipa, &CanBeHooked };
					break;
				}
		}
		catch (...)
		{
		}
		return game;
	}

	VkResult CreateDeviceImpl(PFN_vkCreateDevice create, VkPhysicalDevice physical, const VkDeviceCreateInfo* info,
		const VkAllocationCallbacks* allocator, VkDevice* device, const void* caller)
	{
		if (!create)
			return VK_ERROR_INITIALIZATION_FAILED;

		static thread_local bool inCreateDevice = false;
		if (inCreateDevice)
			return create(physical, info, allocator, device);

		open_rr::VulkanGame game;
		const auto next = [&](VkPhysicalDevice on, const VkDeviceCreateInfo* with, const VkAllocationCallbacks* by, VkDevice* made) {
			return game.instance ? open_rr::CreateVulkanDevice(create, game, on, with, by, made) : create(on, with, by, made);
		};

		ReentryGuard guard(inCreateDevice);

		State& s = S();
		if (IsInternalBridgeBypassed() || IsSelfModuleCaller(caller))
		{
			if (!s.selfSkipLogged.exchange(true, std::memory_order_relaxed))
				Log::Info("Vulkan hooks: bypassing internal D3D12->Vulkan WMMA bridge instance/device");
			return next(physical, info, allocator, device);
		}
		game = GameOf(s, physical);
		if (!IsPhysicalDeviceOf(s, s.remixInstances, physical) && (IsTranslationLayerCaller(caller) || IsIgnoredPhysicalDevice(s, physical)))
		{
			if (!s.translationSkipLogged.exchange(true, std::memory_order_relaxed))
				Log::Info("Vulkan hooks: skipping DXVK/VKD3D translation-layer instance/device (leaving D3D-on-Vulkan untouched)");
			return RemixDevice(next, physical, info, allocator, device);
		}

		{
			std::lock_guard lock(s.mutex);
			if (s.instances.empty())
			{
				Log::Warn("Vulkan hooks: vkCreateDevice called for physical device {} with no tracked VkInstance",
					static_cast<const void*>(physical));
				return next(physical, info, allocator, device);
			}
		}

		s.deviceCalls++;

		std::unique_ptr<DeviceEdit> edit;

		if (s.enabled)
			edit = PrepareDevice(physical, info);

		TryHookLoadedIcd(s);
		VkResult result = next(physical, edit ? &edit->info : info, allocator, device);

		if (result != VK_SUCCESS && edit && edit->record.aco)
		{
			// As it would have been with the option off
			Log::Warn("The driver refused the device with what ACO's kernels need ({}), trying again without", static_cast<int>(result));
			edit = PrepareDevice(physical, info, false);
			if (edit)
				result = next(physical, &edit->info, allocator, device);
			else
				result = next(physical, info, allocator, device);
		}

		if (result != VK_SUCCESS && edit && edit->tensorAdded)
		{
			// The NVX / cooperative-matrix extensions are the part of the edit XeFG can do without: keep the rest and let
			// the SPIR-V programs run every layer
			Log::Warn("The driver refused the device with the tensor/cooperative-matrix extensions ({}), trying again without them",
				static_cast<int>(result));
			edit->DropTensorExtensions();
			result = next(physical, &edit->info, allocator, device);
		}

		if (result != VK_SUCCESS && edit)
		{
			// The driver took the game's request but not the edited one: the game gets the device it asked for, without
			// the bits that were raised in its own structures
			Log::Warn("The driver refused the device with XeFG's features ({}), created as the game asked",
				static_cast<int>(result));
			edit.reset();
			Refuse(physical, "device_features");
			result = next(physical, info, allocator, device);
		}

		if (result == VK_SUCCESS && edit && device && *device)
			DeviceCreated(*edit, *device);

		return result;
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* info,
		const VkAllocationCallbacks* allocator, VkDevice* device)
	{
		return CreateDeviceImpl(S().createDevice, physical, info, allocator, device, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateDeviceViaGipa(VkPhysicalDevice physical, const VkDeviceCreateInfo* info,
		const VkAllocationCallbacks* allocator, VkDevice* device)
	{
		State& s = S();
		PFN_vkCreateDevice next = s.gipaCreateDevice.load(std::memory_order_acquire);
		return CreateDeviceImpl(next ? next : s.createDevice, physical, info, allocator, device, XEFG_RETURN_ADDRESS());
	}

	// OptiScaler hooks vulkan-1.dll before ASI plugins run and returns its own hkvkCreateDevice from
	// vkGetInstanceProcAddr. Wrapping vkGetInstanceProcAddr catches games that resolve vkCreateDevice via GIPA
	// and call OptiScaler's hook directly (whose saved trampoline would otherwise bypass our loader prologue hook).
	// --------------------------------------------------------------------------------------- swapchain / present pacing

	bool IsFifoMode(VkPresentModeKHR mode) noexcept
	{
		return mode == VK_PRESENT_MODE_FIFO_KHR || mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR;
	}

	uint32_t QueryDisplayRefreshHz() noexcept
	{
		DEVMODEW dm{};
		dm.dmSize = sizeof(dm);
		if (HWND fg = GetForegroundWindow())
		{
			if (HMONITOR mon = MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST))
			{
				MONITORINFOEXW mi{};
				mi.cbSize = sizeof(mi);
				if (GetMonitorInfoW(mon, &mi) &&
					EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) &&
					dm.dmDisplayFrequency >= 48u && dm.dmDisplayFrequency <= 1000u)
				{
					return dm.dmDisplayFrequency;
				}
			}
		}
		if (EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &dm) && dm.dmDisplayFrequency >= 48u && dm.dmDisplayFrequency <= 1000u)
			return dm.dmDisplayFrequency;
		return 0;
	}

	VkResult CreateSwapchainImpl(PFN_vkCreateSwapchainKHR next, VkDevice device,
		const VkSwapchainCreateInfoKHR* info, const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain,
		const void* caller, bool isNativeIcd = false)
	{
		if (!next)
			return VK_ERROR_INITIALIZATION_FAILED;

		static thread_local bool inCreateSwapchain = false;
		if (inCreateSwapchain)
			return next(device, info, allocator, swapchain);

		ReentryGuard guard(inCreateSwapchain);

		const VkSwapchainCreateInfoKHR* usedInfo = info;
		VkSwapchainCreateInfoKHR edited{};
		uint32_t capMin = 0, capMax = 0;
		bool boosted = false;

		const uint32_t targetBuffers = GetSwapchainBufferTarget();
		const bool devicePrepared = S().prepared.load(std::memory_order_relaxed) > 0;
		// Never raise minImageCount downstream of Streamline (sl.dlss_g.dll): Streamline already chose its own
		// swapchain image count (e.g. 6) and sized its internal dlfgSwapchain arrays accordingly. Creating 8 images
		// behind Streamline's back causes an out-of-bounds crash on vkAcquireNextImageKHR.
		const bool streamlineLoaded = (GetModuleHandleW(L"sl.dlss_g.dll") != nullptr);
		if (info && info->surface && devicePrepared && !streamlineLoaded)
		{
			if (isNativeIcd)
			{
				// At the ICD boundary, info->surface is already unwrapped by the Vulkan loader; do not pass it
				// back into the loader's vkGetPhysicalDeviceSurfaceCapabilitiesKHR. Rely on RecommendSwapchainImageCount
				// plus the driver-refusal retry fallback below.
				capMin = info->minImageCount;
				capMax = 0u;
				if (targetBuffers >= 6u && info->minImageCount >= 6u && info->minImageCount < targetBuffers)
				{
					const uint32_t recommended = VulkanPolicy::RecommendSwapchainImageCount(
						info->minImageCount, capMin, capMax, targetBuffers);
					if (recommended > info->minImageCount)
					{
						edited = *info;
						edited.minImageCount = recommended;
						usedInfo = &edited;
						boosted = true;
					}
				}
			}
			else
			{
				State& s = S();
				std::shared_lock lifecycleLock(s.instanceLifecycleMutex);
				VulkanHost::DeviceRecord record{};
				bool foundDevice = false;
				{
					std::lock_guard lock(s.mutex);
					auto it = s.devices.find(device);
					if (it == s.devices.end() && s.devices.size() == 1)
						it = s.devices.begin();
					if (it != s.devices.end())
					{
						record = it->second;
						for (const auto& inst : s.instances)
						{
							if (inst.first == record.instance)
							{
								foundDevice = true;
								break;
							}
						}
					}
				}
				if (foundDevice && record.gipa && record.instance && record.physical)
				{
					auto getCaps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
						record.gipa(record.instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
					VkSurfaceCapabilitiesKHR caps{};
					if (getCaps && getCaps(record.physical, info->surface, &caps) == VK_SUCCESS)
					{
						capMin = caps.minImageCount;
						capMax = caps.maxImageCount;
						if (targetBuffers >= 6u && info->minImageCount >= 6u && info->minImageCount < targetBuffers)
						{
							const uint32_t recommended = VulkanPolicy::RecommendSwapchainImageCount(
								info->minImageCount, capMin, capMax, targetBuffers);
							if (recommended > info->minImageCount)
							{
								edited = *info;
								edited.minImageCount = recommended;
								usedInfo = &edited;
								boosted = true;
							}
						}
					}
				}
			}
		}

		VkResult result = next(device, usedInfo, allocator, swapchain);

		if (boosted)
		{
			if (result == VK_SUCCESS)
			{
				Log::Info("Vulkan swapchain: raised minImageCount {} -> {} ({}x{}, surface caps {}..{}, presentMode {}, caller {})",
					info->minImageCount, edited.minImageCount, info->imageExtent.width, info->imageExtent.height,
					capMin, capMax, static_cast<int>(info->presentMode), DescribeModuleOfAddress(caller));
			}
			else
			{
				Log::Warn("Vulkan swapchain: driver refused minImageCount {} ({}), retrying with original {}",
					edited.minImageCount, static_cast<int>(result), info->minImageCount);
				result = next(device, info, allocator, swapchain);
			}
		}
		else if (result == VK_SUCCESS && info && devicePrepared)
		{
			if (streamlineLoaded && targetBuffers > info->minImageCount)
			{
				Log::Info("Vulkan swapchain: created {}x{} preserving Streamline minImageCount={} (skipped downstream boost to {} to prevent sl.dlss_g mismatch crash, presentMode {}, caller {})",
					info->imageExtent.width, info->imageExtent.height, info->minImageCount, targetBuffers,
					static_cast<int>(info->presentMode), DescribeModuleOfAddress(caller));
			}
			else
			{
				Log::Info("Vulkan swapchain: created {}x{} minImageCount={} (target {}, surface caps {}..{}, presentMode {}, caller {})",
					info->imageExtent.width, info->imageExtent.height, info->minImageCount, targetBuffers,
					capMin, capMax, static_cast<int>(info->presentMode), DescribeModuleOfAddress(caller));
			}
		}

		if (result == VK_SUCCESS && info && swapchain && *swapchain && devicePrepared)
		{
			State& s = S();
			std::lock_guard lock(s.mutex);
			if (s.swapchains.size() >= MaxSwapchains)
			{
				s.swapchains.clear();
				s.swapchainDevices.clear();
			}
			s.swapchains[*swapchain] = info->presentMode;
			s.swapchainDevices[*swapchain] = device;
			const uint32_t hz = QueryDisplayRefreshHz();
			if (hz)
			{
				std::lock_guard pLock(s.pacerMutex);
				s.pacer.SetDisplayRefreshHz(hz);
			}
		}

		return result;
	}

	void DestroySwapchainImpl(PFN_vkDestroySwapchainKHR next, VkDevice device, VkSwapchainKHR swapchain,
		const VkAllocationCallbacks* allocator)
	{
		if (!next)
			return;

		static thread_local bool inDestroySwapchain = false;
		if (inDestroySwapchain)
		{
			next(device, swapchain, allocator);
			return;
		}

		ReentryGuard guard(inDestroySwapchain);
		if (swapchain)
		{
			State& s = S();
			std::lock_guard lock(s.mutex);
			s.swapchains.erase(swapchain);
			s.swapchainDevices.erase(swapchain);
		}
		next(device, swapchain, allocator);
	}

	VkResult QueuePresentImpl(PFN_vkQueuePresentKHR next, VkQueue queue, const VkPresentInfoKHR* info, const void* caller)
	{
		if (!next)
			return VK_ERROR_INITIALIZATION_FAILED;

		static thread_local bool inQueuePresent = false;
		if (inQueuePresent)
			return next(queue, info);

		ReentryGuard guard(inQueuePresent);

		State& s = S();
		const bool prepared = s.prepared.load(std::memory_order_relaxed) > 0;
		const bool vkMetering = prepared && s.vkPresentMeteringActive.load(std::memory_order_relaxed);
		const bool pacingActive = prepared && PacingActive(s);
		bool vsyncFifo = false;
		uint64_t waitNs = 0;
		uint64_t diagTargetStepNs = 0;
		uint32_t diagGenCount = 0;

		if ((pacingActive || vkMetering) && info && info->swapchainCount > 0 && info->pSwapchains)
		{
			std::lock_guard lock(s.mutex);
			const auto it = s.swapchains.find(info->pSwapchains[0]);
			if (it != s.swapchains.end())
				vsyncFifo = IsFifoMode(it->second);
		}

		if (pacingActive)
		{

			{
				std::lock_guard lock(s.pacerMutex);
				const bool autoVrr = Plugin::options.autoVrrPacing.load(std::memory_order_relaxed);
				s.pacer.SetAutoVrrEnabled(autoVrr);
				if (autoVrr && s.pacer.displayRefreshHz == 0)
					s.pacer.SetDisplayRefreshHz(QueryDisplayRefreshHz());
				waitNs = s.pacer.ComputePresentWaitNs(NowNs(), vsyncFifo);
				diagTargetStepNs = s.pacer.targetStepNs;
				diagGenCount = s.pacer.generatedCount;
			}

			if (waitNs > 0)
			{
				if (!s.pacingLogged.exchange(true, std::memory_order_relaxed))
					Log::Info("Vulkan present pacer active (V-Sync FIFO off, smoothing multi-frame burst presents)");
				WaitPreciseNs(waitNs);
			}
		}

		if (prepared)
		{
			s.diagPresentCalls.fetch_add(1, std::memory_order_relaxed);
			if (vsyncFifo)
				s.diagPresentFifo.fetch_add(1, std::memory_order_relaxed);
			if (waitNs > 0)
			{
				s.diagPresentPaced.fetch_add(1, std::memory_order_relaxed);
				s.diagPresentWaitSumUs.fetch_add(waitNs / 1000ull, std::memory_order_relaxed);
			}

			if (!s.firstPresentLogged.exchange(true, std::memory_order_relaxed))
			{
				Log::Info("Vulkan present hook: first call intercepted (tid={}, caller={}, swapchains={}, vsyncFifo={}, pacingActive={})",
					GetCurrentThreadId(), DescribeModuleOfAddress(caller),
					info ? info->swapchainCount : 0u, vsyncFifo, pacingActive);
			}

			const bool fgActiveNow = diagGenCount > 0;
			if (fgActiveNow && !s.diagFgWindowStarted.exchange(true, std::memory_order_relaxed))
			{
				// Reset pre-FG counters when Frame Generation first starts so the 12 x 5s diagnostic
				// windows capture real FG pacing rather than loading-screen / menu idle presents.
				s.diagPresentCalls.store(0, std::memory_order_relaxed);
				s.diagPresentPaced.store(0, std::memory_order_relaxed);
				s.diagPresentFifo.store(0, std::memory_order_relaxed);
				s.diagPresentWaitSumUs.store(0, std::memory_order_relaxed);
				s.diagLastLogNs.store(NowNs(), std::memory_order_relaxed);
			}

			const bool wantDiagWindow = fgActiveNow
				? (s.diagLogCount.load(std::memory_order_relaxed) < 12u)
				: !s.diagPreFgLogged.load(std::memory_order_relaxed);
			if (wantDiagWindow)
			{
				const uint64_t nowDiagNs = NowNs();
				uint64_t lastNs = s.diagLastLogNs.load(std::memory_order_relaxed);
				if (lastNs == 0)
				{
					s.diagLastLogNs.compare_exchange_strong(lastNs, nowDiagNs, std::memory_order_relaxed);
				}
				else if (nowDiagNs >= lastNs + 5'000'000'000ull &&
					s.diagLastLogNs.compare_exchange_strong(lastNs, nowDiagNs, std::memory_order_relaxed))
				{
					const uint64_t calls = s.diagPresentCalls.exchange(0, std::memory_order_relaxed);
					const uint64_t paced = s.diagPresentPaced.exchange(0, std::memory_order_relaxed);
					const uint64_t fifo = s.diagPresentFifo.exchange(0, std::memory_order_relaxed);
					const uint64_t waitSumUs = s.diagPresentWaitSumUs.exchange(0, std::memory_order_relaxed);
					const uint64_t avgWaitUs = paced ? (waitSumUs / paced) : 0ull;
					if (fgActiveNow)
						s.diagLogCount.fetch_add(1, std::memory_order_relaxed);
					else
						s.diagPreFgLogged.store(true, std::memory_order_relaxed);
					Log::Info("Vulkan present diag [5s]: calls={}, paced={}, fifoSkipped={}, avgWaitUs={}, targetStepUs={}, genCount={}, tid={}, caller={}",
						calls, paced, fifo, avgWaitUs, diagTargetStepNs / 1000ull, diagGenCount,
						GetCurrentThreadId(), DescribeModuleOfAddress(caller));
				}
			}
		}

		// Opt-in VK_AMD_anti_lag paired PRESENT(N) -> vkQueuePresentKHR -> INPUT(N+1) markers (0% overhead when OFF).
		// Strictly scoped to registered swapchains owned by s.antiLagDevice and to the final (real-frame) present of each MFG batch.
		VkDevice alDevice = VK_NULL_HANDLE;
		PFN_vkAntiLagUpdateAMD alUpdate = nullptr;
		bool wantAntiLag = false;
		bool swapchainOwnedByAlDevice = false;
		bool isRealFramePresent = false;
		bool antiLagRests = false;
		const bool optInAntiLag = Plugin::options.vkAmdAntiLag.load(std::memory_order_relaxed);
		if (prepared && (optInAntiLag || s.antiLagActive.load(std::memory_order_relaxed)))
		{
			std::lock_guard lock(s.mutex);
			alDevice = s.antiLagDevice;
			alUpdate = reinterpret_cast<PFN_vkAntiLagUpdateAMD>(s.antiLagUpdateFn);
			if (alDevice != VK_NULL_HANDLE && info && info->swapchainCount > 0 && info->pSwapchains)
			{
				const auto it = s.swapchainDevices.find(info->pSwapchains[0]);
				swapchainOwnedByAlDevice = (it != s.swapchainDevices.end() && it->second == alDevice);
			}
			antiLagRests = VulkanPolicy::AmdAntiLagRests(s.antiLagDriver, s.antiLagGenCount.load(std::memory_order_relaxed));
			if (antiLagRests != s.antiLagRests.exchange(antiLagRests, std::memory_order_relaxed))
				Log::Info("Vulkan: Anti-Lag 2 {}", antiLagRests ? "rests while frames are generated, RADV would count each of them" : "goes on");
			wantAntiLag = !antiLagRests && swapchainOwnedByAlDevice && VulkanPolicy::ShouldDispatchAmdAntiLag(
				optInAntiLag, s.antiLagVendor, alUpdate != nullptr && alDevice != VK_NULL_HANDLE, s.antiLagGameOwned, false);
			if (wantAntiLag)
			{
				const uint32_t genCount = s.antiLagGenCount.load(std::memory_order_relaxed);
				const uint32_t presentIdx = s.antiLagPresentsInBatch.fetch_add(1, std::memory_order_relaxed) + 1u;
				isRealFramePresent = VulkanPolicy::IsRealFramePresentForAntiLag(true, genCount, presentIdx);
			}
		}

		if (wantAntiLag && isRealFramePresent && s.antiLagHasOpenFrame.load(std::memory_order_relaxed))
		{
			const uint64_t curFrame = s.antiLagFrameIndex.load(std::memory_order_relaxed);
			VkAntiLagPresentationInfoAMD presInfo{
				kVkStructureTypeAntiLagPresentationInfoAMD, nullptr, VK_ANTI_LAG_STAGE_PRESENT_AMD, curFrame
			};
			VkAntiLagDataAMD data{ kVkStructureTypeAntiLagDataAMD, nullptr, VK_ANTI_LAG_MODE_ON_AMD, 0u, &presInfo };
			alUpdate(alDevice, &data);
		}

		DeviceEdit::VkSetPresentConfigNVCompat presentConfig{
			DeviceEdit::kVkStructureTypeSetPresentConfigNV, nullptr, 0u, 0u
		};
		VkPresentInfoKHR meteredInfo{};
		const VkPresentInfoKHR* presentInfo = info;
		if (vkMetering && info)
		{
			const uint32_t genCount = s.vkMeterGenCount.load(std::memory_order_relaxed);
			const uint32_t batchFrames = std::min<uint32_t>(genCount + 1u, 8u);
			const bool wantMeter = (genCount > 0u) &&
				(Pacing::SelectPacingMode(Pacing::PacingRoute::Vulkan, Pacing::kVendorNvidia, Pacing::GpuArch::Nvidia,
					batchFrames, vsyncFifo, { false, false, true }, {}) == Pacing::PacingMode::VkPresentMetering);
			if (wantMeter && s.vkMeterBatchPending.exchange(false, std::memory_order_acq_rel))
			{
				presentConfig.pNext = info->pNext;
				presentConfig.numFramesPerBatch = batchFrames;
				presentConfig.presentConfigFeedback = 0u;
				meteredInfo = *info;
				meteredInfo.pNext = &presentConfig;
				presentInfo = &meteredInfo;
				if (!s.vkMeterActiveLogged.exchange(true, std::memory_order_relaxed))
					Log::Info("vk_present_metering \"state\":\"active\",\"batch\":{}", batchFrames);
			}
		}

		const VkResult presentRes = next(queue, presentInfo);

		if (presentRes == VK_ERROR_DEVICE_LOST && swapchainOwnedByAlDevice && alUpdate)
		{
			std::lock_guard lock(s.mutex);
			s.antiLagDevice = VK_NULL_HANDLE;
			s.antiLagUpdateFn = nullptr;
			s.antiLagActive.store(false, std::memory_order_release);
			s.antiLagHasOpenFrame.store(false, std::memory_order_release);
		}
		else if (wantAntiLag && isRealFramePresent && static_cast<int32_t>(presentRes) >= 0)
		{
			const uint64_t nextFrame = s.antiLagFrameIndex.fetch_add(1, std::memory_order_relaxed) + 1u;
			s.antiLagHasOpenFrame.store(true, std::memory_order_relaxed);
			s.antiLagActive.store(true, std::memory_order_relaxed);
			VkAntiLagPresentationInfoAMD inputInfo{
				kVkStructureTypeAntiLagPresentationInfoAMD, nullptr, VK_ANTI_LAG_STAGE_INPUT_AMD, nextFrame
			};
			VkAntiLagDataAMD data{ kVkStructureTypeAntiLagDataAMD, nullptr, VK_ANTI_LAG_MODE_ON_AMD, 0u, &inputInfo };
			alUpdate(alDevice, &data);
		}
		else if ((!optInAntiLag || antiLagRests) && swapchainOwnedByAlDevice && alUpdate && alDevice &&
			s.antiLagActive.exchange(false, std::memory_order_acq_rel))
		{
			s.antiLagHasOpenFrame.store(false, std::memory_order_relaxed);
			VkAntiLagDataAMD offData{ kVkStructureTypeAntiLagDataAMD, nullptr, VK_ANTI_LAG_MODE_OFF_AMD, 0u, nullptr };
			alUpdate(alDevice, &offData);
		}

		return presentRes;
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR* info,
		const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain)
	{
		State& s = S();
		if (s.icdCreateSwapActive.load(std::memory_order_acquire))
			return s.createSwapchain ? s.createSwapchain(device, info, allocator, swapchain) : VK_ERROR_INITIALIZATION_FAILED;
		return CreateSwapchainImpl(s.createSwapchain, device, info, allocator, swapchain, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR void VKAPI_CALL HookDestroySwapchain(VkDevice device, VkSwapchainKHR swapchain,
		const VkAllocationCallbacks* allocator)
	{
		State& s = S();
		if (s.icdDestroySwapActive.load(std::memory_order_acquire))
		{
			if (s.destroySwapchain)
				s.destroySwapchain(device, swapchain, allocator);
			return;
		}
		DestroySwapchainImpl(s.destroySwapchain, device, swapchain, allocator);
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookQueuePresent(VkQueue queue, const VkPresentInfoKHR* info)
	{
		State& s = S();
		if (s.icdQueuePresentActive.load(std::memory_order_acquire))
			return s.queuePresent ? s.queuePresent(queue, info) : VK_ERROR_INITIALIZATION_FAILED;
		return QueuePresentImpl(s.queuePresent, queue, info, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateSwapchainViaGdpa(VkDevice device, const VkSwapchainCreateInfoKHR* info,
		const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain)
	{
		State& s = S();
		PFN_vkCreateSwapchainKHR next = s.gdpaCreateSwapchain.load(std::memory_order_acquire);
		PFN_vkCreateSwapchainKHR target = next ? next : s.createSwapchain;
		if (s.icdCreateSwapActive.load(std::memory_order_acquire))
			return target ? target(device, info, allocator, swapchain) : VK_ERROR_INITIALIZATION_FAILED;
		return CreateSwapchainImpl(target, device, info, allocator, swapchain, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR void VKAPI_CALL HookDestroySwapchainViaGdpa(VkDevice device, VkSwapchainKHR swapchain,
		const VkAllocationCallbacks* allocator)
	{
		State& s = S();
		PFN_vkDestroySwapchainKHR next = s.gdpaDestroySwapchain.load(std::memory_order_acquire);
		PFN_vkDestroySwapchainKHR target = next ? next : s.destroySwapchain;
		if (s.icdDestroySwapActive.load(std::memory_order_acquire))
		{
			if (target)
				target(device, swapchain, allocator);
			return;
		}
		DestroySwapchainImpl(target, device, swapchain, allocator);
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookQueuePresentViaGdpa(VkQueue queue, const VkPresentInfoKHR* info)
	{
		State& s = S();
		PFN_vkQueuePresentKHR next = s.gdpaQueuePresent.load(std::memory_order_acquire);
		PFN_vkQueuePresentKHR target = next ? next : s.queuePresent;
		if (s.icdQueuePresentActive.load(std::memory_order_acquire))
			return target ? target(queue, info) : VK_ERROR_INITIALIZATION_FAILED;
		return QueuePresentImpl(target, queue, info, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateSwapchainViaGipa(VkDevice device, const VkSwapchainCreateInfoKHR* info,
		const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain)
	{
		State& s = S();
		PFN_vkCreateSwapchainKHR next = s.gipaCreateSwapchain.load(std::memory_order_acquire);
		PFN_vkCreateSwapchainKHR target = next ? next : s.createSwapchain;
		if (s.icdCreateSwapActive.load(std::memory_order_acquire))
			return target ? target(device, info, allocator, swapchain) : VK_ERROR_INITIALIZATION_FAILED;
		return CreateSwapchainImpl(target, device, info, allocator, swapchain, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR void VKAPI_CALL HookDestroySwapchainViaGipa(VkDevice device, VkSwapchainKHR swapchain,
		const VkAllocationCallbacks* allocator)
	{
		State& s = S();
		PFN_vkDestroySwapchainKHR next = s.gipaDestroySwapchain.load(std::memory_order_acquire);
		PFN_vkDestroySwapchainKHR target = next ? next : s.destroySwapchain;
		if (s.icdDestroySwapActive.load(std::memory_order_acquire))
		{
			if (target)
				target(device, swapchain, allocator);
			return;
		}
		DestroySwapchainImpl(target, device, swapchain, allocator);
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookQueuePresentViaGipa(VkQueue queue, const VkPresentInfoKHR* info)
	{
		State& s = S();
		PFN_vkQueuePresentKHR next = s.gipaQueuePresent.load(std::memory_order_acquire);
		PFN_vkQueuePresentKHR target = next ? next : s.queuePresent;
		if (s.icdQueuePresentActive.load(std::memory_order_acquire))
			return target ? target(queue, info) : VK_ERROR_INITIALIZATION_FAILED;
		return QueuePresentImpl(target, queue, info, XEFG_RETURN_ADDRESS());
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookCreateSwapchainViaIcd(VkDevice device, const VkSwapchainCreateInfoKHR* info,
		const VkAllocationCallbacks* allocator, VkSwapchainKHR* swapchain)
	{
		State& s = S();
		PFN_vkCreateSwapchainKHR next = s.icdCreateSwapchain.load(std::memory_order_acquire);
		return CreateSwapchainImpl(next ? next : s.createSwapchain, device, info, allocator, swapchain,
			XEFG_RETURN_ADDRESS(), s.icdCreateSwapIsNative.load(std::memory_order_acquire));
	}

	VKAPI_ATTR void VKAPI_CALL HookDestroySwapchainViaIcd(VkDevice device, VkSwapchainKHR swapchain,
		const VkAllocationCallbacks* allocator)
	{
		State& s = S();
		PFN_vkDestroySwapchainKHR next = s.icdDestroySwapchain.load(std::memory_order_acquire);
		DestroySwapchainImpl(next ? next : s.destroySwapchain, device, swapchain, allocator);
	}

	VKAPI_ATTR VkResult VKAPI_CALL HookQueuePresentViaIcd(VkQueue queue, const VkPresentInfoKHR* info)
	{
		State& s = S();
		PFN_vkQueuePresentKHR next = s.icdQueuePresent.load(std::memory_order_acquire);
		return QueuePresentImpl(next ? next : s.queuePresent, queue, info, XEFG_RETURN_ADDRESS());
	}

	// When vulkan-1.dll's short dispatch stubs (vkGetDeviceProcAddr, vkCreateSwapchainKHR, vkQueuePresentKHR) were
	// already detoured by OptiScaler/overlays and skipped during InstallLoader, Streamline (sl.dlss_g) resolves the
	// ICD/layer device functions directly and bypasses our upstream GIPA/GDPA wrappers. Reading slot 0 of VkDevice's
	// VkLayerDispatchTable bypasses OptiScaler's detoured vkGetDeviceProcAddr so we hook the true downstream ICD /
	// bottom-layer functions, intercepting Streamline's 6-buffer swapchain creation (raising 6->8) and every
	// generated/real vkQueuePresentKHR from sl.dlss_g's pacer thread.
	void InstallDeviceLevelHooks(State& s, const VulkanHost::DeviceRecord& record, VkDevice device) noexcept
	{
		try
		{
			if (!device)
				return;

			std::lock_guard lock(s.install);
			if (s.hookedIcdCreateSwap && s.hookedIcdDestroySwap && s.hookedIcdQueuePresent)
				return;

			std::string gdpaMod;
			const char* gdpaSource = "dispatch-table";
			PFN_vkGetDeviceProcAddr gdpa = ResolveDispatchTableGdpa(s, device, gdpaMod);
			if (!gdpa)
			{
				gdpaSource = "fallback";
				gdpa = s.loaderGdpa;
				if (!gdpa)
					gdpa = s.gipaGetDeviceProcAddr.load(std::memory_order_acquire);
				if (!gdpa && record.gipa && record.instance)
					gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(record.gipa(record.instance, "vkGetDeviceProcAddr"));
				if (!gdpa && s.loaderModule)
					gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(GetProcAddress(s.loaderModule, "vkGetDeviceProcAddr"));
				if (gdpa)
					gdpaMod = DescribeModuleOfAddress(reinterpret_cast<const void*>(gdpa));
			}
			const bool hasCapturedIcd =
				s.capturedIcdCreateSwap.load(std::memory_order_acquire) != nullptr ||
				s.capturedIcdQueuePresent.load(std::memory_order_acquire) != nullptr;
			if (!gdpa && !hasCapturedIcd)
				return;

			if (hasCapturedIcd)
				Log::Info("Vulkan hooks: resolved device procs via icd-capture (fallback {} [{}])", gdpaSource, gdpaMod);
			else
				Log::Info("Vulkan hooks: resolved device proc resolver via {} ({})", gdpaSource, gdpaMod);

			auto isLoaderAddr = [&](void* addr) -> bool {
				if (!addr || !s.loaderModule)
					return false;
				HMODULE mod = nullptr;
				if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
					reinterpret_cast<LPCWSTR>(addr), &mod))
					return false;
				return mod == s.loaderModule;
			};

			auto isOwnHook = [](void* addr) -> bool {
				return addr == reinterpret_cast<void*>(&HookCreateSwapchain) ||
					addr == reinterpret_cast<void*>(&HookCreateSwapchainViaGdpa) ||
					addr == reinterpret_cast<void*>(&HookCreateSwapchainViaGipa) ||
					addr == reinterpret_cast<void*>(&HookCreateSwapchainViaIcd) ||
					addr == reinterpret_cast<void*>(&HookDestroySwapchain) ||
					addr == reinterpret_cast<void*>(&HookDestroySwapchainViaGdpa) ||
					addr == reinterpret_cast<void*>(&HookDestroySwapchainViaGipa) ||
					addr == reinterpret_cast<void*>(&HookDestroySwapchainViaIcd) ||
					addr == reinterpret_cast<void*>(&HookQueuePresent) ||
					addr == reinterpret_cast<void*>(&HookQueuePresentViaGdpa) ||
					addr == reinterpret_cast<void*>(&HookQueuePresentViaGipa) ||
					addr == reinterpret_cast<void*>(&HookQueuePresentViaIcd);
			};

			auto hookIcdFn = [&](const char* name, void* capturedNativeTarget, void* detour, void* rawExport, void*& hookedSlot,
				auto& atomicTramp, std::atomic_bool& activeFlag, std::string& modOut, bool* usedNativeOut) -> bool {
				if (hookedSlot != nullptr)
				{
					modOut = DescribeModuleOfAddress(hookedSlot);
					return true;
				}
				bool usedNative = false;
				void* target = capturedNativeTarget;
				if (target && target != rawExport && !isOwnHook(target))
				{
					usedNative = true;
				}
				else
				{
					PFN_vkVoidFunction fn = gdpa ? gdpa(device, name) : nullptr;
					target = reinterpret_cast<void*>(fn);
				}
				if (!target || target == rawExport || isOwnHook(target))
					return false;
				if (isLoaderAddr(target) && IsUnsafeShortStub(target))
					return false;
				using FnType = decltype(atomicTramp.load());
				FnType tramp = nullptr;
				if (MH_CreateHook(target, detour, reinterpret_cast<void**>(&tramp)) != MH_OK || !tramp)
					return false;
				atomicTramp.store(tramp, std::memory_order_release);
				if (MH_EnableHook(target) != MH_OK)
				{
					atomicTramp.store(nullptr, std::memory_order_release);
					MH_RemoveHook(target);
					return false;
				}
				hookedSlot = target;
				activeFlag.store(true, std::memory_order_release);
				if (usedNativeOut)
					*usedNativeOut = usedNative;
				modOut = DescribeModuleOfAddress(target);
				return true;
			};

			std::string createMod = "none";
			std::string destroyMod = "none";
			std::string presentMod = "none";
			bool createUsedNative = false;

			const bool hookedCreate = hookIcdFn("vkCreateSwapchainKHR", s.capturedIcdCreateSwap.load(std::memory_order_acquire),
				reinterpret_cast<void*>(&HookCreateSwapchainViaIcd),
				s.rawCreateSwapchain, s.hookedIcdCreateSwap, s.icdCreateSwapchain, s.icdCreateSwapActive, createMod, &createUsedNative);
			if (hookedCreate && createUsedNative)
				s.icdCreateSwapIsNative.store(true, std::memory_order_release);
			const bool hookedDestroy = hookIcdFn("vkDestroySwapchainKHR", s.capturedIcdDestroySwap.load(std::memory_order_acquire),
				reinterpret_cast<void*>(&HookDestroySwapchainViaIcd),
				s.rawDestroySwapchain, s.hookedIcdDestroySwap, s.icdDestroySwapchain, s.icdDestroySwapActive, destroyMod, nullptr);
			const bool hookedPresent = hookIcdFn("vkQueuePresentKHR", s.capturedIcdQueuePresent.load(std::memory_order_acquire),
				reinterpret_cast<void*>(&HookQueuePresentViaIcd),
				s.rawQueuePresent, s.hookedIcdQueuePresent, s.icdQueuePresent, s.icdQueuePresentActive, presentMod, nullptr);

			if (hookedPresent)
				s.presentHooked.store(true, std::memory_order_relaxed);

			find_hudless::vk::Start({ device, record.physical, record.instance, record.gipa, gdpa }, [](void* code) { return CanBeHooked(code); });
			if (StartRayQueries(record, device, gdpa))
			{
				RayQueries& r = Rays();
				std::string where = "none";
				// Pipelines last: a shader that isn't known stays as it is
				if (hookIcdFn("vkDestroyShaderModule", nullptr, reinterpret_cast<void*>(&HookDestroyShaderModule), nullptr, r.hooked[0], r.destroyModule, r.active[0], where, nullptr) &&
					hookIcdFn("vkCreateShaderModule", nullptr, reinterpret_cast<void*>(&HookCreateShaderModule), nullptr, r.hooked[1], r.createModule, r.active[1], where, nullptr) &&
					hookIcdFn("vkCreateComputePipelines", nullptr, reinterpret_cast<void*>(&HookCreateComputePipelines), nullptr, r.hooked[2], r.createPipelines, r.active[2], where, nullptr))
					r.of.store(device, std::memory_order_release);
				else
					Log::Warn("Vulkan ray queries: the device's functions can't be hooked, nothing is changed");
			}

			if (s.hookedIcdCreateSwap || s.hookedIcdDestroySwap || s.hookedIcdQueuePresent)
			{
				Log::Info("Vulkan hooks: installed device-level hooks (createSwapchain={} [{}], destroySwapchain={} [{}], queuePresent={} [{}]) for 8-buffer MFG & present pacing",
					hookedCreate, createMod, hookedDestroy, destroyMod, hookedPresent, presentMod);
			}
		}
		catch (...)
		{
		}
	}

	// Safe per-device swapchain/present interception via vkGetDeviceProcAddr:
	// When OptiScaler/Detours has already patched vulkan-1.dll's short device-dispatch stubs, inline hooking
	// vkCreateSwapchainKHR/vkQueuePresentKHR is skipped for safety. Wrapping them here for prepared game devices
	// restores 6->8 MFG swapchain buffering and CPU present pacing without touching DXVK/VKD3D or bridge devices.
	PFN_vkVoidFunction GetDeviceProcAddrImpl(PFN_vkGetDeviceProcAddr next, VkDevice device, const char* pName)
	{
		if (!next)
			return nullptr;

		static thread_local bool inGdpa = false;
		if (inGdpa)
			return next(device, pName);

		ReentryGuard guard(inGdpa);
		PFN_vkVoidFunction fn = next(device, pName);

		if (!fn || !pName || !device)
			return fn;

		if (const auto own = RemixFunction(next, device, pName, fn))
			return own;

		State& s = S();
		if (!s.enabled || s.prepared.load(std::memory_order_relaxed) == 0)
			return fn;

		const bool isCreateSwap = (std::strcmp(pName, "vkCreateSwapchainKHR") == 0);
		const bool isDestroySwap = (!isCreateSwap && std::strcmp(pName, "vkDestroySwapchainKHR") == 0);
		const bool isPresent = (!isCreateSwap && !isDestroySwap && std::strcmp(pName, "vkQueuePresentKHR") == 0);
		if (!isCreateSwap && !isDestroySwap && !isPresent)
			return fn;

		bool trackedDevice = false;
		{
			std::lock_guard lock(s.mutex);
			trackedDevice = (s.devices.find(device) != s.devices.end());
		}
		if (!trackedDevice)
			return fn;

		void* addr = reinterpret_cast<void*>(fn);
		if (isCreateSwap)
		{
			if (s.icdCreateSwapActive.load(std::memory_order_acquire))
				return fn;
			if (addr != s.rawCreateSwapchain &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchain) &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchainViaGdpa) &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchainViaGipa) &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchainViaIcd))
			{
				s.gdpaCreateSwapchain.store(reinterpret_cast<PFN_vkCreateSwapchainKHR>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateSwapchainViaGdpa);
			}
		}
		else if (isDestroySwap)
		{
			if (s.icdDestroySwapActive.load(std::memory_order_acquire))
				return fn;
			if (addr != s.rawDestroySwapchain &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchain) &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchainViaGdpa) &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchainViaGipa) &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchainViaIcd))
			{
				s.gdpaDestroySwapchain.store(reinterpret_cast<PFN_vkDestroySwapchainKHR>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroySwapchainViaGdpa);
			}
		}
		else if (isPresent)
		{
			if (s.icdQueuePresentActive.load(std::memory_order_acquire))
				return fn;
			if (addr != s.rawQueuePresent &&
				addr != reinterpret_cast<void*>(&HookQueuePresent) &&
				addr != reinterpret_cast<void*>(&HookQueuePresentViaGdpa) &&
				addr != reinterpret_cast<void*>(&HookQueuePresentViaGipa) &&
				addr != reinterpret_cast<void*>(&HookQueuePresentViaIcd))
			{
				s.gdpaQueuePresent.store(reinterpret_cast<PFN_vkQueuePresentKHR>(fn), std::memory_order_release);
				s.presentHooked.store(true, std::memory_order_relaxed);
				if (!s.gdpaPresentLogged.exchange(true, std::memory_order_relaxed))
					Log::Info("Vulkan hooks: wrapped swapchain/present via vkGetDeviceProcAddr (pacing & 8-buffer MFG ready)");
				return reinterpret_cast<PFN_vkVoidFunction>(&HookQueuePresentViaGdpa);
			}
		}

		return fn;
	}

	VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetDeviceProcAddr(VkDevice device, const char* pName)
	{
		return GetDeviceProcAddrImpl(S().loaderGdpa, device, pName);
	}

	VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetDeviceProcAddrViaGipa(VkDevice device, const char* pName)
	{
		State& s = S();
		PFN_vkGetDeviceProcAddr next = s.gipaGetDeviceProcAddr.load(std::memory_order_acquire);
		return GetDeviceProcAddrImpl(next ? next : s.loaderGdpa, device, pName);
	}

	// OptiScaler hooks vulkan-1.dll before ASI plugins run and returns its own hkvkCreateDevice from
	// vkGetInstanceProcAddr. Wrapping vkGetInstanceProcAddr catches games and Streamline plugins that resolve
	// instance/device procs (including vkGetDeviceProcAddr and swapchain/present) via GIPA.
	VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetInstanceProcAddr(VkInstance instance, const char* pName)
	{
		State& s = S();
		if (instance)
			TrackLateInstance(instance, XEFG_RETURN_ADDRESS());

		PFN_vkVoidFunction fn = s.loaderGipa ? s.loaderGipa(instance, pName) : nullptr;

		if (!fn || !pName)
			return fn;

		if (std::strncmp(pName, "vkGetPhysicalDeviceProperties2", 30) == 0 && OfRemix(instance)) // and ...KHR
		{
			if (fn != reinterpret_cast<PFN_vkVoidFunction>(&HookRemixProperties2))
				Remix().properties.store(reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(fn), std::memory_order_release);
			return reinterpret_cast<PFN_vkVoidFunction>(&HookRemixProperties2);
		}
		if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0 && OfRemix(instance)) // the loader's own as well: its stub is too short to be hooked
		{
			if (fn != reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddrViaGipa))
				s.gipaGetDeviceProcAddr.store(reinterpret_cast<PFN_vkGetDeviceProcAddr>(fn), std::memory_order_release);
			return reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddrViaGipa);
		}

		if (std::strcmp(pName, "vkCreateDevice") == 0)
		{
			void* addr = reinterpret_cast<void*>(fn);
			if (addr != s.rawCreateDevice &&
				addr != reinterpret_cast<void*>(&HookCreateDevice) &&
				addr != reinterpret_cast<void*>(&HookCreateDeviceViaGipa))
			{
				s.gipaCreateDevice.store(reinterpret_cast<PFN_vkCreateDevice>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateDeviceViaGipa);
			}
		}
		else if (std::strcmp(pName, "vkCreateInstance") == 0)
		{
			void* addr = reinterpret_cast<void*>(fn);
			if (addr != s.rawCreateInstance &&
				addr != reinterpret_cast<void*>(&HookCreateInstance) &&
				addr != reinterpret_cast<void*>(&HookCreateInstanceViaGipa))
			{
				s.gipaCreateInstance.store(reinterpret_cast<PFN_vkCreateInstance>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateInstanceViaGipa);
			}
		}
		else if (std::strcmp(pName, "vkDestroyInstance") == 0)
		{
			void* addr = reinterpret_cast<void*>(fn);
			if (addr != s.rawDestroyInstance &&
				addr != reinterpret_cast<void*>(&HookDestroyInstance) &&
				addr != reinterpret_cast<void*>(&HookDestroyInstanceViaGipa))
			{
				s.gipaDestroyInstance.store(reinterpret_cast<State::DestroyInstanceFn>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyInstanceViaGipa);
			}
		}
		else if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
		{
			void* addr = reinterpret_cast<void*>(fn);
			if (addr != s.rawGetDeviceProcAddr &&
				addr != reinterpret_cast<void*>(&HookGetDeviceProcAddr) &&
				addr != reinterpret_cast<void*>(&HookGetDeviceProcAddrViaGipa))
			{
				s.gipaGetDeviceProcAddr.store(reinterpret_cast<PFN_vkGetDeviceProcAddr>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddrViaGipa);
			}
		}
		else if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)
		{
			if (s.icdCreateSwapActive.load(std::memory_order_acquire))
				return fn;
			void* addr = reinterpret_cast<void*>(fn);
			if (addr != s.rawCreateSwapchain &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchain) &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchainViaGdpa) &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchainViaGipa) &&
				addr != reinterpret_cast<void*>(&HookCreateSwapchainViaIcd))
			{
				s.gipaCreateSwapchain.store(reinterpret_cast<PFN_vkCreateSwapchainKHR>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateSwapchainViaGipa);
			}
		}
		else if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0)
		{
			if (s.icdDestroySwapActive.load(std::memory_order_acquire))
				return fn;
			void* addr = reinterpret_cast<void*>(fn);
			if (addr != s.rawDestroySwapchain &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchain) &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchainViaGdpa) &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchainViaGipa) &&
				addr != reinterpret_cast<void*>(&HookDestroySwapchainViaIcd))
			{
				s.gipaDestroySwapchain.store(reinterpret_cast<PFN_vkDestroySwapchainKHR>(fn), std::memory_order_release);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroySwapchainViaGipa);
			}
		}
		else if (std::strcmp(pName, "vkQueuePresentKHR") == 0)
		{
			if (s.icdQueuePresentActive.load(std::memory_order_acquire))
				return fn;
			void* addr = reinterpret_cast<void*>(fn);
			if (addr != s.rawQueuePresent &&
				addr != reinterpret_cast<void*>(&HookQueuePresent) &&
				addr != reinterpret_cast<void*>(&HookQueuePresentViaGdpa) &&
				addr != reinterpret_cast<void*>(&HookQueuePresentViaGipa) &&
				addr != reinterpret_cast<void*>(&HookQueuePresentViaIcd))
			{
				s.gipaQueuePresent.store(reinterpret_cast<PFN_vkQueuePresentKHR>(fn), std::memory_order_release);
				s.presentHooked.store(true, std::memory_order_relaxed);
				return reinterpret_cast<PFN_vkVoidFunction>(&HookQueuePresentViaGipa);
			}
		}

		return fn;
	}

	// ------------------------------------------------------------------------------------------------ install

	// With the install lock held
	bool InstallLoader(HMODULE loader, std::string& why)
	{
		State& s = S();

		auto create = GetProcAddress(loader, "vkCreateInstance");
		auto createDevice = GetProcAddress(loader, "vkCreateDevice");
		auto gipa = GetProcAddress(loader, "vkGetInstanceProcAddr");

		if (!create || !createDevice || !gipa)
		{
			why = "vulkan-1.dll has no vkCreateInstance, vkCreateDevice or vkGetInstanceProcAddr";
			return false;
		}

		if (const auto status = MH_Initialize(); status != MH_OK && status != MH_ERROR_ALREADY_INITIALIZED)
		{
			why = std::string("MinHook can't start: ") + MH_StatusToString(status);
			return false;
		}

		s.loaderModule = loader;
		s.rawCreateInstance = reinterpret_cast<void*>(create);
		s.rawCreateDevice = reinterpret_cast<void*>(createDevice);
		s.loaderGipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(gipa);

		auto fail = [&why](const char* what, MH_STATUS status)
			{
				why = std::string(what) + ": " + MH_StatusToString(status);
				return false;
			};

		if (const auto status = MH_CreateHook(reinterpret_cast<void*>(create), reinterpret_cast<void*>(&HookCreateInstance),
				reinterpret_cast<void**>(&s.createInstance)); status != MH_OK)
			return fail("Can't hook vkCreateInstance", status);

		if (const auto status = MH_CreateHook(reinterpret_cast<void*>(createDevice), reinterpret_cast<void*>(&HookCreateDevice),
				reinterpret_cast<void**>(&s.createDevice)); status != MH_OK)
		{
			MH_RemoveHook(reinterpret_cast<void*>(create));
			return fail("Can't hook vkCreateDevice", status);
		}

		if (const auto status = MH_EnableHook(reinterpret_cast<void*>(create)); status != MH_OK)
		{
			MH_RemoveHook(reinterpret_cast<void*>(create));
			MH_RemoveHook(reinterpret_cast<void*>(createDevice));
			return fail("Can't enable the vkCreateInstance hook", status);
		}

		if (const auto status = MH_EnableHook(reinterpret_cast<void*>(createDevice)); status != MH_OK)
		{
			MH_DisableHook(reinterpret_cast<void*>(create));
			MH_RemoveHook(reinterpret_cast<void*>(create));
			MH_RemoveHook(reinterpret_cast<void*>(createDevice));
			return fail("Can't enable the vkCreateDevice hook", status);
		}

		// Optional present/swapchain hooks for recorded-mode frame pacing (non-fatal if unavailable).
		// Installed BEFORE enabling HookGetInstanceProcAddr so all s.raw* pointers are populated before
		// any thread can enter HookGetInstanceProcAddr (zero init-order data race).
		// Device-level Vulkan loader exports (vkCreateSwapchainKHR, vkDestroySwapchainKHR, vkQueuePresentKHR) are tiny
		// dispatch stubs (mov rax, [rcx]; jmp [rax+off]). If OptiScaler/Detours already patched a stub (0xE9/0xEB/0xFF 0x25),
		// layering MinHook over the detoured short stub can corrupt the trampoline and crash during swapchain creation.
		auto tryHook = [&](HMODULE mod, const char* name, void* detour, void** rawOut, auto& trampolineOut, bool skipUnsafeStub) -> bool {
			FARPROC proc = GetProcAddress(mod, name);
			if (!proc)
				return false;
			*rawOut = reinterpret_cast<void*>(proc);
			if (skipUnsafeStub && IsUnsafeShortStub(reinterpret_cast<const void*>(proc)))
			{
				Log::Info("Vulkan hooks: skipping inline hook on {} (short/already-detoured dispatch stub)", name);
				return false;
			}
			std::remove_reference_t<decltype(trampolineOut)> tramp = nullptr;
			if (MH_CreateHook(reinterpret_cast<void*>(proc), detour, reinterpret_cast<void**>(&tramp)) != MH_OK)
				return false;
			trampolineOut = tramp;
			if (MH_EnableHook(reinterpret_cast<void*>(proc)) != MH_OK)
			{
				trampolineOut = nullptr;
				MH_RemoveHook(reinterpret_cast<void*>(proc));
				return false;
			}
			return true;
		};

		tryHook(loader, "vkDestroyInstance", reinterpret_cast<void*>(&HookDestroyInstance), &s.rawDestroyInstance, s.destroyInstance, false);
		s.gdpaHooked = tryHook(loader, "vkGetDeviceProcAddr", reinterpret_cast<void*>(&HookGetDeviceProcAddr), &s.rawGetDeviceProcAddr, s.loaderGdpa, true);
		tryHook(loader, "vkCreateSwapchainKHR", reinterpret_cast<void*>(&HookCreateSwapchain), &s.rawCreateSwapchain, s.createSwapchain, true);
		tryHook(loader, "vkDestroySwapchainKHR", reinterpret_cast<void*>(&HookDestroySwapchain), &s.rawDestroySwapchain, s.destroySwapchain, true);
		s.presentHooked.store(tryHook(loader, "vkQueuePresentKHR", reinterpret_cast<void*>(&HookQueuePresent), &s.rawQueuePresent, s.queuePresent, true), std::memory_order_relaxed);

		PFN_vkGetInstanceProcAddr gipaTrampoline = nullptr;
		if (MH_CreateHook(reinterpret_cast<void*>(gipa), reinterpret_cast<void*>(&HookGetInstanceProcAddr),
				reinterpret_cast<void**>(&gipaTrampoline)) == MH_OK)
		{
			s.loaderGipa = gipaTrampoline;
			if (MH_EnableHook(reinterpret_cast<void*>(gipa)) == MH_OK)
			{
				s.gipaHooked = true;
			}
			else
			{
				s.loaderGipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(gipa);
				MH_RemoveHook(reinterpret_cast<void*>(gipa));
				Log::Warn("Vulkan hooks: couldn't enable vkGetInstanceProcAddr hook, using loader detours only");
			}
		}
		else
		{
			Log::Warn("Vulkan hooks: couldn't hook vkGetInstanceProcAddr, using loader detours only");
		}

		s.loaderHooked = true;
		return true;
	}

	void InstallFromLoad(HMODULE loader) noexcept
	{
		bool installedNow = false;
		try
		{
			State& s = S();
			std::lock_guard lock(s.install);

			if (s.loaderHooked)
				return;

			std::string why;

			if (InstallLoader(loader, why))
			{
				SetHookState(VulkanRuntime::Hooks::Installed, {});
				Log::Info("Vulkan hooks installed on vkCreateInstance and vkCreateDevice, vulkan-1.dll was just loaded");
				installedNow = true;
			}
			else
			{
				SetHookState(VulkanRuntime::Hooks::Failed, why);
				Log::Error("Vulkan hooks: {}", why);
			}
		}
		catch (...)
		{
		}

		if (installedNow)
			VulkanPrograms::PreloadAsync();
	}

	bool IsLoaderName(const wchar_t* name)
	{
		const wchar_t* leaf = name;

		for (const wchar_t* p = name; *p; ++p)
		{
			if (*p == L'\\' || *p == L'/')
				leaf = p + 1;
		}

		return _wcsicmp(leaf, L"vulkan-1.dll") == 0 || _wcsicmp(leaf, L"vulkan-1") == 0;
	}

	void OnLoadLibraryObserved(LPCWSTR name, HMODULE module)
	{
		State& s = S();
		if (!s.loaderHooked && IsLoaderName(name))
		{
			InstallFromLoad(module);
		}
		else if (!s.icdGipaTramp.load(std::memory_order_acquire) && IsKnownIcdName(name))
		{
			TryHookLoadedIcd(s);
		}
	}

	// With the install lock held: vulkan-1.dll isn't loaded, catch its loading via the shared LoadLibraryExW hook.
	bool HookLoading(std::string& why)
	{
		return AmdLinAlgUnlock::RegisterLoadLibraryObserver(&OnLoadLibraryObserved, why);
	}
} // namespace

void VulkanHost::Start(const char* caller)
{
	bool shouldPreload = false;
	{
		State& s = S();
		std::lock_guard lock(s.install);

		if (s.started)
			return;

		// Process-wide guard: even if two copies of this DLL are ever loaded from different folders in the same
		// process, only the first one may install MinHook detours on vulkan-1.dll.
		const std::wstring guardName = L"Local\\XeFgVulkanHostHookGuard_" + std::to_wstring(GetCurrentProcessId());
		HANDLE guardMutex = CreateMutexW(nullptr, FALSE, guardName.c_str());
		if (guardMutex && GetLastError() == ERROR_ALREADY_EXISTS)
		{
			CloseHandle(guardMutex);
			s.started = true;
			Log::Info("Vulkan hooks are already owned by another instance in this process ({}); skipping duplicate install", caller);
			return;
		}
		// Intentionally kept open for the lifetime of the process when this instance owns the hooks.

		s.started = true;

		if (const HMODULE loader = GetModuleHandleW(LoaderName))
		{
			std::string why;

			if (InstallLoader(loader, why))
			{
				SetHookState(VulkanRuntime::Hooks::Installed, {});
				Log::Info("Vulkan hooks installed on vkCreateInstance and vkCreateDevice ({}). A game that already has its "
					"Vulkan device isn't covered, see the VulkanHooks notes in the readme", caller);
				shouldPreload = true;
			}
			else
			{
				SetHookState(VulkanRuntime::Hooks::Failed, why);
				Log::Error("Vulkan hooks: {}", why);
			}
		}
		else
		{
			std::string why;

			if (!HookLoading(why))
			{
				SetHookState(VulkanRuntime::Hooks::Failed, why);
				Log::Error("Vulkan hooks: {}", why);
				return;
			}

			SetHookState(VulkanRuntime::Hooks::Waiting, {});
			Log::Info("vulkan-1.dll isn't loaded yet ({}), the Vulkan hooks go in when it is", caller);

			// It may have been loaded between the check and the hook
			if (const HMODULE loader = GetModuleHandleW(LoaderName); loader && !s.loaderHooked)
			{
				std::string late;

				if (InstallLoader(loader, late))
				{
					SetHookState(VulkanRuntime::Hooks::Installed, {});
					Log::Info("Vulkan hooks installed on vkCreateInstance and vkCreateDevice");
					shouldPreload = true;
				}
				else
				{
					SetHookState(VulkanRuntime::Hooks::Failed, late);
					Log::Error("Vulkan hooks: {}", late);
				}
			}
		}
	}

	if (shouldPreload)
		VulkanPrograms::PreloadAsync();
}

void VulkanHost::SetEnabled(bool enabled)
{
	State& s = S();

	if (s.enabled.exchange(enabled) != enabled)
		Log::Info("Vulkan hooks {}", enabled ? "on" : "off, they only pass the game's calls on");
}

bool VulkanHost::Find(VkDevice device, DeviceRecord& out)
{
	State& s = S();
	std::lock_guard lock(s.mutex);

	const auto found = s.devices.find(device);

	if (found == s.devices.end())
		return false;

	out = found->second;
	return true;
}

VkDevice VulkanHost::DeviceOf(VkCommandBuffer commandBuffer, DeviceRecord& out)
{
	State& s = S();
	std::lock_guard lock(s.mutex);

	for (const auto& [device, record] : s.devices)
		if (*reinterpret_cast<const void* const*>(device) == *reinterpret_cast<const void* const*>(commandBuffer))
		{
			out = record;
			return device;
		}
	return VK_NULL_HANDLE;
}

std::string VulkanHost::RefusalFor(VkPhysicalDevice physical)
{
	State& s = S();
	std::lock_guard lock(s.mutex);

	const auto found = s.refused.find(physical);
	return found == s.refused.end() ? std::string() : found->second;
}

void VulkanHost::SetInternalBridgeBypass(bool bypass) noexcept
{
	if (bypass)
		++gInternalBridgeBypassDepth;
	else if (gInternalBridgeBypassDepth > 0)
		--gInternalBridgeBypassDepth;
}

namespace
{
	// Hold a 1 ms Windows system timer while Vulkan FG is actively generating (f5low-fg timerraise::Hold)
	// so Sleep(1) calls in Streamline/game threads never round up to 15.6 ms and drop 4x-6x generated frames.
	// Skipped under Wine/Proton; uses GetProcAddress on winmm.dll so winmm proxy DLLs forward cleanly.
	void SetSystemTimerRaised(State& s, bool on) noexcept
	{
		if (WineCompat::IsWineOrProton())
			return;
		if (s.timerPeriodRaised.load(std::memory_order_relaxed) == on)
			return;
		using TimerPeriodFn = UINT(WINAPI*)(UINT);
		static const HMODULE winmm = LoadLibraryW(L"winmm.dll");
		static const auto beginPeriod = winmm ? reinterpret_cast<TimerPeriodFn>(GetProcAddress(winmm, "timeBeginPeriod")) : nullptr;
		static const auto endPeriod = winmm ? reinterpret_cast<TimerPeriodFn>(GetProcAddress(winmm, "timeEndPeriod")) : nullptr;
		if (!beginPeriod || !endPeriod)
			return;
		if (on)
		{
			if (!s.timerPeriodRaised.exchange(true, std::memory_order_acq_rel))
			{
				if (beginPeriod(1u) != 0u)
					s.timerPeriodRaised.store(false, std::memory_order_release);
			}
		}
		else
		{
			if (s.timerPeriodRaised.exchange(false, std::memory_order_acq_rel))
				endPeriod(1u);
		}
	}
}

void VulkanHost::NotifyBatchStart(uint32_t generatedCount) noexcept
{
	State& s = S();
	s.antiLagGenCount.store(generatedCount, std::memory_order_relaxed);
	s.antiLagPresentsInBatch.store(0, std::memory_order_relaxed);
	s.vkMeterGenCount.store(generatedCount, std::memory_order_relaxed);
	s.vkMeterBatchPending.store(generatedCount > 0u, std::memory_order_release);
	if (!PacingActive(s))
		return;
	SetSystemTimerRaised(s, true);
	uint64_t sourceWaitNs = 0;
	{
		std::lock_guard lock(s.pacerMutex);
		s.pacer.SetSourcePacingEnabled(Plugin::options.vkSourcePacing.load(std::memory_order_relaxed));
		s.pacer.OnBatchStart(NowNs(), generatedCount);
		sourceWaitNs = s.pacer.TakeSourceWaitNs();
	}
	if (sourceWaitNs > 0)
		WaitPreciseNs(sourceWaitNs);
}

bool VulkanHost::AntiLagRests() noexcept
{
	return S().antiLagRests.load(std::memory_order_relaxed);
}

void VulkanHost::NotifyPaused() noexcept
{
	State& s = S();
	s.antiLagGenCount.store(0, std::memory_order_relaxed);
	s.antiLagPresentsInBatch.store(0, std::memory_order_relaxed);
	s.vkMeterGenCount.store(0, std::memory_order_relaxed);
	s.vkMeterBatchPending.store(false, std::memory_order_release);
	SetSystemTimerRaised(s, false);
	std::lock_guard lock(s.pacerMutex);
	s.pacer.OnPaused();
}

VulkanRuntime::Status VulkanHost::Snapshot()
{
	State& s = S();
	VulkanRuntime::Status status;

	{
		std::lock_guard lock(s.mutex);
		status.hooks = s.hooks;
		status.detail = s.detail;
		status.refusal = s.lastRefusal;
	}

	status.enabled = s.enabled;
	status.instances = s.instanceCalls;
	status.devices = s.deviceCalls;
	status.prepared = s.prepared;

	return status;
}
