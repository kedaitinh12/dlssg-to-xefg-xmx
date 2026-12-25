// Windows-only verification for src/host/XeFgHostTailJump.asm:
// Verifies PROC FRAME unwind info, rcx/rdx preservation, nullptr -> -1 fallback,
// and that _ReturnAddress() in the real target stays inside the caller module
// rather than the stub DLL.

#ifndef _WIN32
int main() { return 0; }
#else

#include <Windows.h>
#include <intrin.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef BUILD_STUB_DLL

static void* g_fakeSetEnabled = nullptr;
static void* g_fakeSetLatency = nullptr;
static void* g_lastPreHandle = nullptr;
static uint32_t g_lastPreEnable = 0;
static void* g_lastPreLatencyCtx = nullptr;

#pragma comment(linker, "/EXPORT:xefgSwapChainSetEnabled=xefgSwapChainSetEnabled_Stub")
#pragma comment(linker, "/EXPORT:xefgSwapChainSetLatencyReduction=xefgSwapChainSetLatencyReduction_Stub")

extern "C" __declspec(dllexport) void SetFakeTargets(void* setEnabled, void* setLatency) noexcept
{
	g_fakeSetEnabled = setEnabled;
	g_fakeSetLatency = setLatency;
}

extern "C" __declspec(dllexport) void GetLastPreArgs(void** outHandle, uint32_t* outEnable, void** outCtx) noexcept
{
	if (outHandle) *outHandle = g_lastPreHandle;
	if (outEnable) *outEnable = g_lastPreEnable;
	if (outCtx) *outCtx = g_lastPreLatencyCtx;
}

extern "C" void* XeFgHost_PreSetEnabled(void* hSwapChain, uint32_t enable) noexcept
{
	g_lastPreHandle = hSwapChain;
	g_lastPreEnable = enable;
	return g_fakeSetEnabled;
}

extern "C" void* XeFgHost_PreSetLatencyReduction(void* hSwapChain, void* hXeLLContext) noexcept
{
	g_lastPreHandle = hSwapChain;
	g_lastPreLatencyCtx = hXeLLContext;
	return g_fakeSetLatency;
}

#else

#define CHECK(cond)                                                              \
	do                                                                           \
	{                                                                            \
		if (!(cond))                                                             \
		{                                                                        \
			std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
			return 1;                                                            \
		}                                                                        \
	} while (0)

static void* g_capturedRetAddr = nullptr;
static void* g_capturedHandle = nullptr;
static uint32_t g_capturedEnable = 0;
static void* g_capturedCtx = nullptr;
static USHORT g_capturedFrames = 0;

static int32_t FakeRealSetEnabled(void* hSwapChain, uint32_t enable) noexcept
{
	g_capturedRetAddr = _ReturnAddress();
	g_capturedHandle = hSwapChain;
	g_capturedEnable = enable;
	void* frames[8]{};
	g_capturedFrames = RtlCaptureStackBackTrace(0, 8, frames, nullptr);
	return 0;
}

static int32_t FakeRealSetLatencyReduction(void* hSwapChain, void* hXeLLContext) noexcept
{
	g_capturedRetAddr = _ReturnAddress();
	g_capturedHandle = hSwapChain;
	g_capturedCtx = hXeLLContext;
	void* frames[8]{};
	g_capturedFrames = RtlCaptureStackBackTrace(0, 8, frames, nullptr);
	return 0;
}

static HMODULE ModuleFromAddress(void* addr) noexcept
{
	HMODULE mod = nullptr;
	GetModuleHandleExW(
		GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		reinterpret_cast<LPCWSTR>(addr),
		&mod);
	return mod;
}

int main()
{
	HMODULE stubMod = LoadLibraryW(L"host_tailjump_stub.dll");
	CHECK(stubMod != nullptr);

	using SetFakeTargetsFn = void (*)(void*, void*);
	using SetEnabledFn = int32_t (*)(void*, uint32_t);
	using SetLatencyFn = int32_t (*)(void*, void*);

	auto setTargets = reinterpret_cast<SetFakeTargetsFn>(GetProcAddress(stubMod, "SetFakeTargets"));
	auto setEnabled = reinterpret_cast<SetEnabledFn>(GetProcAddress(stubMod, "xefgSwapChainSetEnabled"));
	auto setLatency = reinterpret_cast<SetLatencyFn>(GetProcAddress(stubMod, "xefgSwapChainSetLatencyReduction"));
	CHECK(setTargets != nullptr && setEnabled != nullptr && setLatency != nullptr);

	void* const fakeHandle = reinterpret_cast<void*>(static_cast<uintptr_t>(0x123456789ABCDEF0ULL));
	void* const fakeCtx = reinterpret_cast<void*>(static_cast<uintptr_t>(0x0FEDCBA987654321ULL));

	// 1. nullptr target -> XEFG_SWAPCHAIN_RESULT_ERROR_UNINITIALIZED (-1)
	setTargets(nullptr, nullptr);
	CHECK(setEnabled(fakeHandle, 1u) == -1);
	CHECK(setLatency(fakeHandle, fakeCtx) == -1);

	// 2. Tail-jump -> _ReturnAddress() must be in caller EXE, not stub DLL
	HMODULE exeMod = GetModuleHandleW(nullptr);
	CHECK(exeMod != nullptr && exeMod != stubMod);
	setTargets(reinterpret_cast<void*>(&FakeRealSetEnabled), reinterpret_cast<void*>(&FakeRealSetLatencyReduction));

	g_capturedRetAddr = nullptr;
	g_capturedHandle = nullptr;
	g_capturedEnable = 0;
	g_capturedFrames = 0;
	CHECK(setEnabled(fakeHandle, 1u) == 0);
	CHECK(g_capturedHandle == fakeHandle);
	CHECK(g_capturedEnable == 1u);
	CHECK(g_capturedFrames >= 2);
	CHECK(ModuleFromAddress(g_capturedRetAddr) == exeMod);
	CHECK(ModuleFromAddress(g_capturedRetAddr) != stubMod);

	g_capturedRetAddr = nullptr;
	g_capturedHandle = nullptr;
	g_capturedCtx = nullptr;
	g_capturedFrames = 0;
	CHECK(setLatency(fakeHandle, fakeCtx) == 0);
	CHECK(g_capturedHandle == fakeHandle);
	CHECK(g_capturedCtx == fakeCtx);
	CHECK(g_capturedFrames >= 2);
	CHECK(ModuleFromAddress(g_capturedRetAddr) == exeMod);
	CHECK(ModuleFromAddress(g_capturedRetAddr) != stubMod);

	std::printf("PASS: host_tailjump_test verified _ReturnAddress() in caller module and PROC FRAME unwind.\n");
	return 0;
}

#endif
#endif
