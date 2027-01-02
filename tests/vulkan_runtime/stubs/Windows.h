// Just enough of the Win32 API to syntax check the Windows-only sources on Linux (tests/vulkan_runtime/check_syntax.sh).
// Nothing here runs, the declarations are the real ones' shapes.
#pragma once

// Names that Windows' own headers take (rpcndr.h, minwindef.h): a variable of such a name builds everywhere but there
#ifdef XEMFG_NAMES_OF_WINDOWS // check_syntax.sh
#define small char
#define near
#define far
#define hyper __int64
#endif
#include <cstddef>
#include <cstdint>
#include <cwchar>

#define WINAPI
#define NTAPI
#define CALLBACK
#define APIENTRY
#define STDMETHODCALLTYPE
#ifndef MIDL_INTERFACE
#define MIDL_INTERFACE(x) struct
#endif
#define MAX_PATH 260
#define CP_UTF8 65001
#define __stdcall
#define _M_X64 1

#define VOID void
using BYTE = uint8_t;
using BOOLEAN = uint8_t;
using DWORD = uint32_t;
using DWORD64 = uint64_t;
using BOOL = int;
using INT = int;
using UINT = unsigned int;
using SHORT = int16_t;
using USHORT = uint16_t;
using WORD = uint16_t;
using ULONG = uint32_t;
using ULONGLONG = unsigned long long;
using LONGLONG = long long;
using LONG = long;
using FLOAT = float;
using WCHAR = wchar_t;
using HANDLE = void*;
using PVOID = void*;
using LPVOID = void*;
using LPCVOID = const void*;
using SIZE_T = size_t;
using ULONG_PTR = uintptr_t;
using UINT_PTR = uintptr_t;
using DWORD_PTR = uintptr_t;
using LPCWSTR = const wchar_t*;
using LPWSTR = wchar_t*;
using LPCSTR = const char*;
using LPSTR = char*;
using HRESULT = int32_t;
using NTSTATUS = int32_t;
struct HINSTANCE__;
using HMODULE = HINSTANCE__*;
using HINSTANCE = HINSTANCE__*;
struct HWND__;
using HWND = HWND__*;
struct HRSRC__;
using HRSRC = HRSRC__*;
using HGLOBAL = void*;
#define GMEM_MOVEABLE 0x0002
#define CF_UNICODETEXT 13
using FARPROC = long long (*)();

struct LUID
{
	DWORD LowPart;
	LONG HighPart;
};

#define TRUE 1
#define FALSE 0
#define S_OK ((HRESULT)0)
#define S_FALSE ((HRESULT)1)
#define E_FAIL ((HRESULT)0x80004005L)
#define E_INVALIDARG ((HRESULT)0x80070057L)
#define E_OUTOFMEMORY ((HRESULT)0x8007000EL)
#define E_NOINTERFACE ((HRESULT)0x80004002L)
#define E_NOTIMPL ((HRESULT)0x80004001L)
#define E_POINTER ((HRESULT)0x80004003L)
#define FAILED(hr) (((HRESULT)(hr)) < 0)
#define SUCCEEDED(hr) (((HRESULT)(hr)) >= 0)

#define LOAD_LIBRARY_AS_DATAFILE 0x00000002
#define LOAD_LIBRARY_AS_IMAGE_RESOURCE 0x00000020
#define LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE 0x00000040
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800

#define GET_MODULE_HANDLE_EX_FLAG_PIN 0x00000001
#define GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT 0x00000002
#define GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS 0x00000004

#define MAKEINTRESOURCEW(i) ((LPCWSTR)((ULONG_PTR)((WORD)(i))))

struct GUID
{
	uint32_t Data1;
	uint16_t Data2;
	uint16_t Data3;
	uint8_t Data4[8];
};
using IID = GUID;
using REFIID = const IID&;
using REFGUID = const GUID&;
#ifndef XEFG_STUB_GUID_EQ_DEFINED
#define XEFG_STUB_GUID_EQ_DEFINED
inline bool operator==(const GUID& a, const GUID& b) noexcept
{
	return a.Data1 == b.Data1 && a.Data2 == b.Data2 && a.Data3 == b.Data3 &&
		a.Data4[0] == b.Data4[0] && a.Data4[1] == b.Data4[1] && a.Data4[2] == b.Data4[2] && a.Data4[3] == b.Data4[3] &&
		a.Data4[4] == b.Data4[4] && a.Data4[5] == b.Data4[5] && a.Data4[6] == b.Data4[6] && a.Data4[7] == b.Data4[7];
}
inline bool operator!=(const GUID& a, const GUID& b) noexcept { return !(a == b); }
#endif

inline constexpr IID IID_Stub{};
#define __uuidof(x) IID_Stub
template <class T> inline void** XefgPpvArgs(T** pp) { return reinterpret_cast<void**>(pp); }
inline void** XefgPpvArgs(void** pp) { return pp; }
#define IID_PPV_ARGS(ppType) IID_Stub, XefgPpvArgs(ppType)

#define EXCEPTION_MAXIMUM_PARAMETERS 15
#define EXCEPTION_ACCESS_VIOLATION ((DWORD)0xC0000005L)
#define EXCEPTION_ILLEGAL_INSTRUCTION ((DWORD)0xC000001DL)
#define EXCEPTION_INT_DIVIDE_BY_ZERO ((DWORD)0xC0000094L)
#define EXCEPTION_PRIV_INSTRUCTION ((DWORD)0xC0000096L)
#define EXCEPTION_IN_PAGE_ERROR ((DWORD)0xC0000006L)
#define EXCEPTION_STACK_OVERFLOW ((DWORD)0xC00000FDL)
#define EXCEPTION_CONTINUE_EXECUTION (-1)
#define EXCEPTION_CONTINUE_SEARCH 0
#define EXCEPTION_EXECUTE_HANDLER 1

struct EXCEPTION_RECORD
{
	DWORD ExceptionCode;
	DWORD ExceptionFlags;
	EXCEPTION_RECORD* ExceptionRecord;
	PVOID ExceptionAddress;
	DWORD NumberParameters;
	ULONG_PTR ExceptionInformation[EXCEPTION_MAXIMUM_PARAMETERS];
};

struct CONTEXT
{
	DWORD64 Rip;
	DWORD64 Rsp;
	DWORD64 Rbp;
	DWORD64 Rax;
	DWORD64 Rbx;
	DWORD64 Rcx;
	DWORD64 Rdx;
	DWORD64 Rsi;
	DWORD64 Rdi;
	DWORD64 R8;
	DWORD64 R9;
	DWORD64 R10;
	DWORD64 R11;
	DWORD64 R12;
	DWORD64 R13;
	DWORD64 R14;
	DWORD64 R15;
};

struct EXCEPTION_POINTERS
{
	EXCEPTION_RECORD* ExceptionRecord;
	CONTEXT* ContextRecord;
};

using LPTOP_LEVEL_EXCEPTION_FILTER = LONG(WINAPI*)(EXCEPTION_POINTERS*);
using WAITORTIMERCALLBACK = void(CALLBACK*)(PVOID, BOOLEAN);

#define INFINITE 0xFFFFFFFFu
#define WAIT_OBJECT_0 0x00000000u
#define WAIT_TIMEOUT 0x00000102u
#define WT_EXECUTEONLYONCE 0x00000008u
#define WT_EXECUTELONGFUNCTION 0x00000010u
#define DUPLICATE_SAME_ACCESS 0x00000002u

#define GENERIC_READ 0x80000000u
#define GENERIC_WRITE 0x40000000u
#define GENERIC_ALL 0x10000000u
#define FILE_APPEND_DATA 0x0004u
#define FILE_SHARE_READ 0x00000001u
#define FILE_SHARE_WRITE 0x00000002u
#define FILE_SHARE_DELETE 0x00000004u
#define FILE_READ_ATTRIBUTES 0x0080u
#define FILE_ATTRIBUTE_NORMAL 0x00000080u
#define CREATE_ALWAYS 2u
#define OPEN_EXISTING 3u
#define OPEN_ALWAYS 4u
#define INVALID_HANDLE_VALUE ((HANDLE)(intptr_t)-1)
#define INVALID_HANDLE_VALUE_WAIT ((HANDLE)(intptr_t)-1)

struct SECURITY_ATTRIBUTES
{
	DWORD nLength;
	LPVOID lpSecurityDescriptor;
	BOOL bInheritHandle;
};

struct RECT
{
	LONG left;
	LONG top;
	LONG right;
	LONG bottom;
};

extern "C++"
{
	FARPROC GetProcAddress(HMODULE module, const char* name);
	HMODULE GetModuleHandleA(LPCSTR name);
	HMODULE GetModuleHandleW(LPCWSTR name);
	BOOL GetModuleHandleExW(DWORD flags, LPCWSTR nameOrAddress, HMODULE* module);
	HMODULE LoadLibraryA(LPCSTR name);
	HMODULE LoadLibraryW(LPCWSTR name);
	HMODULE LoadLibraryExW(LPCWSTR name, HANDLE file, DWORD flags);
	BOOL FreeLibrary(HMODULE module);
	DWORD WINAPI GetModuleFileNameA(HMODULE hModule, LPSTR lpFilename, DWORD nSize);
	DWORD GetModuleFileNameW(HMODULE module, wchar_t* path, DWORD size);
	UINT WINAPI GetSystemDirectoryW(LPWSTR lpBuffer, UINT uSize);
	DWORD GetEnvironmentVariableW(LPCWSTR name, LPWSTR value, DWORD size);
	DWORD GetEnvironmentVariableA(LPCSTR name, LPSTR value, DWORD size);
	BOOL SetEnvironmentVariableW(LPCWSTR name, LPCWSTR value);
	HRSRC FindResourceW(HMODULE hModule, LPCWSTR lpName, LPCWSTR lpType);
	DWORD SizeofResource(HMODULE hModule, HRSRC hResInfo);
	HGLOBAL LoadResource(HMODULE hModule, HRSRC hResInfo);
	LPVOID LockResource(HGLOBAL hResData);
	LPTOP_LEVEL_EXCEPTION_FILTER SetUnhandledExceptionFilter(LPTOP_LEVEL_EXCEPTION_FILTER lpTopLevelExceptionFilter);
	#define ERROR_ALREADY_EXISTS 183L
	struct SYSTEMTIME
	{
		WORD wYear;
		WORD wMonth;
		WORD wDayOfWeek;
		WORD wDay;
		WORD wHour;
		WORD wMinute;
		WORD wSecond;
		WORD wMilliseconds;
	};
	void GetLocalTime(SYSTEMTIME* lpSystemTime);
	BOOL IsDebuggerPresent();
	void OutputDebugStringA(const char* lpOutputString);
	DWORD GetLastError();
	void SetLastError(DWORD error);
	DWORD GetCurrentProcessId();
	DWORD GetCurrentThreadId();
	HANDLE GetCurrentThread();
	HANDLE GetCurrentProcess();
	BOOL TerminateProcess(HANDLE, UINT);
	#define MEM_COMMIT 0x00001000u
	#define MEM_PRIVATE 0x00020000u
	#define MEM_MAPPED 0x00040000u
	#define MEM_IMAGE 0x01000000u
	#define PAGE_NOACCESS 0x01u
	#define PAGE_READONLY 0x02u
	#define PAGE_READWRITE 0x04u
	#define PAGE_WRITECOPY 0x08u
	#define PAGE_EXECUTE_READ 0x20u
	#define PAGE_EXECUTE_READWRITE 0x40u
	#define PAGE_EXECUTE_WRITECOPY 0x80u
	#define PAGE_GUARD 0x100u
	struct MEMORY_BASIC_INFORMATION
	{
		void* BaseAddress;
		void* AllocationBase;
		DWORD AllocationProtect;
		size_t RegionSize;
		DWORD State;
		DWORD Protect;
		DWORD Type;
	};
	SIZE_T WINAPI VirtualQuery(LPCVOID lpAddress, MEMORY_BASIC_INFORMATION* lpBuffer, SIZE_T dwLength);
	BOOL VirtualProtect(LPVOID lpAddress, SIZE_T dwSize, DWORD flNewProtect, DWORD* lpflOldProtect);
	HANDLE CreateMutexW(void* lpMutexAttributes, BOOL bInitialOwner, LPCWSTR lpName);
	HANDLE CreateEventW(void* lpEventAttributes, BOOL bManualReset, BOOL bInitialState, LPCWSTR lpName);
	BOOL SetEvent(HANDLE hEvent);
	BOOL ResetEvent(HANDLE hEvent);
	BOOL RegisterWaitForSingleObject(HANDLE* phNewWaitObject, HANDLE hObject, WAITORTIMERCALLBACK Callback,
		PVOID Context, ULONG dwMilliseconds, ULONG dwFlags);
	BOOL UnregisterWaitEx(HANDLE WaitHandle, HANDLE CompletionEvent);
	BOOL DuplicateHandle(HANDLE hSourceProcessHandle, HANDLE hSourceHandle, HANDLE hTargetProcessHandle,
		HANDLE* lpTargetHandle, DWORD dwDesiredAccess, BOOL bInheritHandle, DWORD dwOptions);
	union LARGE_INTEGER { int64_t QuadPart; };
	BOOL QueryPerformanceCounter(LARGE_INTEGER* lpPerformanceCount);
	BOOL QueryPerformanceFrequency(LARGE_INTEGER* lpFrequency);
	BOOL SetWaitableTimer(HANDLE hTimer, const LARGE_INTEGER* lpDueTime, long lPeriod,
		void* pfnCompletionRoutine, void* lpArgToCompletionRoutine, BOOL fResume);
	DWORD WaitForSingleObject(HANDLE hHandle, DWORD dwMilliseconds);
	DWORD WaitForMultipleObjects(DWORD nCount, const HANDLE* lpHandles, BOOL bWaitAll, DWORD dwMilliseconds);
	BOOL CloseHandle(HANDLE hObject);
	// The .session marker's owner check (src/loader/SessionMarkerWin.h)
	#define PROCESS_QUERY_LIMITED_INFORMATION 0x1000
	#define STILL_ACTIVE 259L
	#define ERROR_ACCESS_DENIED 5L
	HANDLE OpenProcess(DWORD dwDesiredAccess, BOOL bInheritHandle, DWORD dwProcessId);
	BOOL GetExitCodeProcess(HANDLE hProcess, DWORD* lpExitCode);
	BOOL QueryFullProcessImageNameW(HANDLE hProcess, DWORD dwFlags, wchar_t* lpExeName, DWORD* lpdwSize);
	struct BY_HANDLE_FILE_INFORMATION
	{
		DWORD dwVolumeSerialNumber;
		DWORD nFileIndexHigh;
		DWORD nFileIndexLow;
	};
	HANDLE CreateFileW(LPCWSTR lpFileName, DWORD dwDesiredAccess, DWORD dwShareMode,
		void* lpSecurityAttributes, DWORD dwCreationDisposition, DWORD dwFlagsAndAttributes, HANDLE hTemplateFile);
	BOOL WriteFile(HANDLE hFile, LPCVOID lpBuffer, DWORD nNumberOfBytesToWrite, DWORD* lpNumberOfBytesWritten, void* lpOverlapped);
	BOOL DeleteFileW(LPCWSTR lpFileName);
	BOOL GetFileInformationByHandle(HANDLE hFile, BY_HANDLE_FILE_INFORMATION* lpFileInformation);
	void Sleep(DWORD dwMilliseconds);
	using LPTHREAD_START_ROUTINE = DWORD(WINAPI*)(LPVOID);
	HANDLE CreateThread(SECURITY_ATTRIBUTES* lpThreadAttributes, SIZE_T dwStackSize, LPTHREAD_START_ROUTINE lpStartAddress,
		LPVOID lpParameter, DWORD dwCreationFlags, DWORD* lpThreadId);
	inline void YieldProcessor() {}
	inline BOOL SwitchToThread() { return 0; }
	struct FILETIME { DWORD dwLowDateTime; DWORD dwHighDateTime; };
	enum GET_FILEEX_INFO_LEVELS { GetFileExInfoStandard = 0 };
	struct WIN32_FILE_ATTRIBUTE_DATA {
		DWORD dwFileAttributes;
		FILETIME ftCreationTime;
		FILETIME ftLastAccessTime;
		FILETIME ftLastWriteTime;
		DWORD nFileSizeHigh;
		DWORD nFileSizeLow;
	};
	BOOL GetFileAttributesExW(LPCWSTR, GET_FILEEX_INFO_LEVELS, void*);
	ULONGLONG GetTickCount64();
	int WideCharToMultiByte(UINT codePage, DWORD flags, const wchar_t* wide, int wideCount, char* narrow, int narrowCount,
		const char* defaultChar, BOOL* usedDefault);
	int MultiByteToWideChar(UINT codePage, DWORD flags, const char* narrow, int narrowCount, wchar_t* wide, int wideCount);
	#define ENUM_CURRENT_SETTINGS ((DWORD)-1)
	struct DEVMODEW
	{
		WORD dmSize;
		DWORD dmDisplayFrequency;
	};
	struct HMONITOR__;
	using HMONITOR = HMONITOR__*;
	#define MONITOR_DEFAULTTONEAREST 0x00000002
	#define CCHDEVICENAME 32
	struct MONITORINFOEXW
	{
		DWORD cbSize;
		wchar_t szDevice[CCHDEVICENAME];
	};
	HWND GetForegroundWindow();
	DWORD GetWindowThreadProcessId(HWND, DWORD*);
	SHORT GetAsyncKeyState(int);
	HGLOBAL GlobalAlloc(UINT, SIZE_T);
	LPVOID GlobalLock(HGLOBAL);
	BOOL GlobalUnlock(HGLOBAL);
	HGLOBAL GlobalFree(HGLOBAL);
	BOOL OpenClipboard(HWND);
	BOOL EmptyClipboard();
	HANDLE SetClipboardData(UINT, HANDLE);
	BOOL CloseClipboard();
	BOOL SetThreadPriority(HANDLE, int);
	int GetThreadPriority(HANDLE);
	constexpr int THREAD_PRIORITY_BELOW_NORMAL = -1;
	constexpr int THREAD_PRIORITY_NORMAL = 0;
	constexpr int THREAD_PRIORITY_ERROR_RETURN = 0x7FFFFFFF;
	HMONITOR MonitorFromWindow(HWND hwnd, DWORD dwFlags);
	BOOL GetMonitorInfoW(HMONITOR hMonitor, MONITORINFOEXW* lpmi);
	BOOL EnumDisplaySettingsW(LPCWSTR lpszDeviceName, DWORD iModeNum, DEVMODEW* lpDevMode);

	#define DISPLAY_DEVICE_ATTACHED_TO_DESKTOP 0x00000001u
	struct DISPLAY_DEVICEW
	{
		DWORD cb;
		WCHAR DeviceName[32];
		WCHAR DeviceString[128];
		DWORD StateFlags;
		WCHAR DeviceID[128];
		WCHAR DeviceKey[128];
	};
	using PDISPLAY_DEVICEW = DISPLAY_DEVICEW*;
	BOOL EnumDisplayDevicesW(LPCWSTR lpDevice, DWORD iDevNum, PDISPLAY_DEVICEW lpDisplayDevice, DWORD dwFlags);
	inline PVOID InterlockedExchangePointer(PVOID volatile* Target, PVOID Value)
	{
		PVOID prev = *Target;
		*Target = Value;
		return prev;
	}
	int _wcslwr_s(wchar_t* str, size_t numberOfElements);
	template <size_t N> inline int _wcslwr_s(wchar_t (&str)[N]) { return _wcslwr_s(str, N); }
	int _wcsicmp(const wchar_t* a, const wchar_t* b);
	int _wcsnicmp(const wchar_t* a, const wchar_t* b, size_t count);

	// std::filesystem::path::c_str() is wchar_t on Windows and char on the Linux this is checked on; these overloads let
	// the sources' calls with a path's c_str() parse here. They are not Win32 functions.
	int _wcsicmp(const char* a, const wchar_t* b);
	HMODULE LoadLibraryW(const char* name);
	HANDLE CreateFileW(const char* lpFileName, DWORD dwDesiredAccess, DWORD dwShareMode,
		void* lpSecurityAttributes, DWORD dwCreationDisposition, DWORD dwFlagsAndAttributes, HANDLE hTemplateFile);
	BOOL DeleteFileW(const char* lpFileName);
}

// v17r56b: atomic CSV rename stub for Linux check_syntax
#ifndef MOVEFILE_REPLACE_EXISTING
#define MOVEFILE_REPLACE_EXISTING 0x1
#endif
#ifndef MOVEFILE_WRITE_THROUGH
#define MOVEFILE_WRITE_THROUGH 0x8
#endif
#ifndef ERROR_SHARING_VIOLATION
#define ERROR_SHARING_VIOLATION 32L
#endif
#ifndef ERROR_LOCK_VIOLATION
#define ERROR_LOCK_VIOLATION 33L
#endif
inline BOOL MoveFileExW(LPCWSTR, LPCWSTR, DWORD) { return TRUE; }

// v17r59b: PE/memory/calling-convention stubs for Linux check_syntax (XeFgHost, XeFgPatchTransaction, ExecuteGuard)
#ifndef __cdecl
#define __cdecl
#endif

#ifndef IMAGE_DOS_SIGNATURE
#define IMAGE_DOS_SIGNATURE 0x5A4Du
#endif
#ifndef IMAGE_NT_SIGNATURE
#define IMAGE_NT_SIGNATURE 0x00004550u
#endif
#ifndef IMAGE_FILE_MACHINE_AMD64
#define IMAGE_FILE_MACHINE_AMD64 0x8664u
#endif
#ifndef IMAGE_NT_OPTIONAL_HDR64_MAGIC
#define IMAGE_NT_OPTIONAL_HDR64_MAGIC 0x20Bu
#endif
#ifndef IMAGE_DIRECTORY_ENTRY_EXCEPTION
#define IMAGE_DIRECTORY_ENTRY_EXCEPTION 3u
#endif
#ifndef IMAGE_SCN_MEM_EXECUTE
#define IMAGE_SCN_MEM_EXECUTE 0x20000000u
#endif
#ifndef IMAGE_SCN_MEM_READ
#define IMAGE_SCN_MEM_READ 0x40000000u
#endif
#ifndef IMAGE_SCN_MEM_WRITE
#define IMAGE_SCN_MEM_WRITE 0x80000000u
#endif

struct IMAGE_DOS_HEADER
{
	WORD e_magic;
	WORD e_cblp;
	WORD e_cp;
	WORD e_crlc;
	WORD e_cparhdr;
	WORD e_minalloc;
	WORD e_maxalloc;
	WORD e_ss;
	WORD e_sp;
	WORD e_csum;
	WORD e_ip;
	WORD e_cs;
	WORD e_lfarlc;
	WORD e_ovno;
	WORD e_res[4];
	WORD e_oemid;
	WORD e_oeminfo;
	WORD e_res2[10];
	LONG e_lfanew;
};

struct IMAGE_FILE_HEADER
{
	WORD Machine;
	WORD NumberOfSections;
	DWORD TimeDateStamp;
	DWORD PointerToSymbolTable;
	DWORD NumberOfSymbols;
	WORD SizeOfOptionalHeader;
	WORD Characteristics;
};

struct IMAGE_DATA_DIRECTORY
{
	DWORD VirtualAddress;
	DWORD Size;
};

struct IMAGE_OPTIONAL_HEADER64
{
	WORD Magic;
	BYTE MajorLinkerVersion;
	BYTE MinorLinkerVersion;
	DWORD SizeOfCode;
	DWORD SizeOfInitializedData;
	DWORD SizeOfUninitializedData;
	DWORD AddressOfEntryPoint;
	DWORD BaseOfCode;
	ULONGLONG ImageBase;
	DWORD SectionAlignment;
	DWORD FileAlignment;
	WORD MajorOperatingSystemVersion;
	WORD MinorOperatingSystemVersion;
	WORD MajorImageVersion;
	WORD MinorImageVersion;
	WORD MajorSubsystemVersion;
	WORD MinorSubsystemVersion;
	DWORD Win32VersionValue;
	DWORD SizeOfImage;
	DWORD SizeOfHeaders;
	DWORD CheckSum;
	WORD Subsystem;
	WORD DllCharacteristics;
	ULONGLONG SizeOfStackReserve;
	ULONGLONG SizeOfStackCommit;
	ULONGLONG SizeOfHeapReserve;
	ULONGLONG SizeOfHeapCommit;
	DWORD LoaderFlags;
	DWORD NumberOfRvaAndSizes;
	IMAGE_DATA_DIRECTORY DataDirectory[16];
};

struct IMAGE_NT_HEADERS64
{
	DWORD Signature;
	IMAGE_FILE_HEADER FileHeader;
	IMAGE_OPTIONAL_HEADER64 OptionalHeader;
};

struct IMAGE_SECTION_HEADER
{
	BYTE Name[8];
	union
	{
		DWORD PhysicalAddress;
		DWORD VirtualSize;
	} Misc;
	DWORD VirtualAddress;
	DWORD SizeOfRawData;
	DWORD PointerToRawData;
	DWORD PointerToRelocations;
	DWORD PointerToLinenumbers;
	WORD NumberOfRelocations;
	WORD NumberOfLinenumbers;
	DWORD Characteristics;
};

struct RUNTIME_FUNCTION
{
	DWORD BeginAddress;
	DWORD EndAddress;
	DWORD UnwindData;
};

#ifndef IMAGE_FIRST_SECTION
#define IMAGE_FIRST_SECTION(ntheader) 	((IMAGE_SECTION_HEADER*)((BYTE*)(ntheader) + offsetof(IMAGE_NT_HEADERS64, OptionalHeader) + (ntheader)->FileHeader.SizeOfOptionalHeader))
#endif

extern "C" {
	BOOL ReadProcessMemory(HANDLE hProcess, LPCVOID lpBaseAddress, LPVOID lpBuffer, SIZE_T nSize, SIZE_T* lpNumberOfBytesRead);
	BOOL FlushInstructionCache(HANDLE hProcess, LPCVOID lpBaseAddress, SIZE_T dwSize);
	USHORT RtlCaptureStackBackTrace(ULONG FramesToSkip, ULONG FramesToCapture, PVOID* BackTrace, ULONG* BackTraceHash);
}

struct HKEY__ { int unused; };
using HKEY = HKEY__*;
using LSTATUS = long;
#define HKEY_LOCAL_MACHINE ((HKEY)(uintptr_t)0x80000002u)
constexpr LSTATUS ERROR_SUCCESS = 0;
constexpr DWORD RRF_RT_REG_DWORD = 0x00000010u;
inline LSTATUS RegGetValueW(HKEY, LPCWSTR, LPCWSTR, DWORD, DWORD*, void*, DWORD*) { return 2; }

struct TP_TIMER {};
using PTP_TIMER = TP_TIMER*;
struct TP_CALLBACK_INSTANCE {};
using PTP_CALLBACK_INSTANCE = TP_CALLBACK_INSTANCE*;
using PTP_TIMER_CALLBACK = void(WINAPI*)(PTP_CALLBACK_INSTANCE, void*, PTP_TIMER);
union ULARGE_INTEGER { struct { DWORD LowPart; DWORD HighPart; }; uint64_t QuadPart; };
inline PTP_TIMER CreateThreadpoolTimer(PTP_TIMER_CALLBACK, void*, void*) { return nullptr; }
inline void SetThreadpoolTimer(PTP_TIMER, FILETIME*, DWORD, DWORD) {}
inline void WaitForThreadpoolTimerCallbacks(PTP_TIMER, BOOL) {}
inline void CloseThreadpoolTimer(PTP_TIMER) {}
using PTP_SIMPLE_CALLBACK = void(WINAPI*)(PTP_CALLBACK_INSTANCE, void*);
inline BOOL TrySubmitThreadpoolCallback(PTP_SIMPLE_CALLBACK, void*, void*) { return 0; }
inline BOOL CallbackMayRunLong(PTP_CALLBACK_INSTANCE) { return 1; }
inline void FreeLibraryWhenCallbackReturns(PTP_CALLBACK_INSTANCE, HMODULE) {}
template <size_t N> inline int strcpy_s(char (&dst)[N], const char* src) { return (dst && src) ? 0 : 1; }

// v17r75: EAT auto-attach & LdrRegisterDllNotification stubs for Linux check_syntax
using PWSTR = wchar_t*;
#ifndef MEM_COMMIT
#define MEM_COMMIT 0x1000u
#endif
#ifndef MEM_RESERVE
#define MEM_RESERVE 0x2000u
#endif
#ifndef MEM_RELEASE
#define MEM_RELEASE 0x8000u
#endif
#ifndef MEM_FREE
#define MEM_FREE 0x10000u
#endif
inline LPVOID WINAPI VirtualAlloc(LPVOID, SIZE_T, DWORD, DWORD) { return nullptr; }
inline BOOL WINAPI VirtualFree(LPVOID, SIZE_T, DWORD) { return FALSE; }
#ifndef IMAGE_DIRECTORY_ENTRY_EXPORT
#define IMAGE_DIRECTORY_ENTRY_EXPORT 0u
#endif
struct IMAGE_EXPORT_DIRECTORY
{
	DWORD Characteristics;
	DWORD TimeDateStamp;
	WORD MajorVersion;
	WORD MinorVersion;
	DWORD Name;
	DWORD Base;
	DWORD NumberOfFunctions;
	DWORD NumberOfNames;
	DWORD AddressOfFunctions;
	DWORD AddressOfNames;
	DWORD AddressOfNameOrdinals;
};
