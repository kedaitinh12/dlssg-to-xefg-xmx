// Minimal DbgHelp stub for Linux syntax checks (tests/vulkan_runtime/check_syntax.sh).
#pragma once
#include "Windows.h"

#define SYMOPT_UNDNAME 0x00000002
#define SYMOPT_DEFERRED_LOADS 0x00000004
#define SYMOPT_LOAD_LINES 0x00000010
#define MAX_SYM_NAME 2000

enum MINIDUMP_TYPE : uint32_t
{
	MiniDumpNormal = 0x00000000,
	MiniDumpWithDataSegs = 0x00000001,
	MiniDumpWithFullMemory = 0x00000002,
	MiniDumpWithHandleData = 0x00000004,
	MiniDumpWithUnloadedModules = 0x00000020,
	MiniDumpWithIndirectlyReferencedMemory = 0x00000040,
	MiniDumpWithThreadInfo = 0x00001000,
};

struct MINIDUMP_EXCEPTION_INFORMATION
{
	DWORD ThreadId;
	EXCEPTION_POINTERS* ExceptionPointers;
	BOOL ClientPointers;
};

struct MINIDUMP_USER_STREAM_INFORMATION;
struct MINIDUMP_CALLBACK_INFORMATION;

struct SYMBOL_INFO
{
	uint32_t SizeOfStruct;
	uint32_t TypeIndex;
	uint64_t Reserved[2];
	uint32_t Index;
	uint32_t Size;
	uint64_t ModBase;
	uint32_t Flags;
	uint64_t Value;
	uint64_t Address;
	uint32_t Register;
	uint32_t Scope;
	uint32_t Tag;
	uint32_t NameLen;
	uint32_t MaxNameLen;
	char Name[1];
};

struct IMAGEHLP_LINE64
{
	DWORD SizeOfStruct;
	void* Key;
	DWORD LineNumber;
	char* FileName;
	uint64_t Address;
};

struct IMAGEHLP_MODULE64
{
	DWORD SizeOfStruct;
	uint64_t BaseOfImage;
	DWORD ImageSize;
	DWORD TimeDateStamp;
	DWORD CheckSum;
	DWORD NumSyms;
	int SymType;
	char ModuleName[32];
	char ImageName[256];
	char LoadedImageName[256];
};

extern "C++"
{
	BOOL WINAPI MiniDumpWriteDump(HANDLE hProcess, DWORD ProcessId, HANDLE hFile, MINIDUMP_TYPE DumpType,
		const MINIDUMP_EXCEPTION_INFORMATION* ExceptionParam,
		const MINIDUMP_USER_STREAM_INFORMATION* UserStreamParam,
		const MINIDUMP_CALLBACK_INFORMATION* CallbackParam);
	DWORD SymSetOptions(DWORD SymOptions);
	BOOL SymInitialize(HANDLE hProcess, LPCSTR UserSearchPath, BOOL fInvadeProcess);
	BOOL SymCleanup(HANDLE hProcess);
	BOOL SymFromAddr(HANDLE hProcess, uint64_t Address, uint64_t* Displacement, SYMBOL_INFO* Symbol);
	BOOL SymGetLineFromAddr64(HANDLE hProcess, uint64_t qwAddr, DWORD* pdwDisplacement, IMAGEHLP_LINE64* Line64);
	BOOL SymGetModuleInfo64(HANDLE hProcess, uint64_t qwAddr, IMAGEHLP_MODULE64* ModuleInfo);
}
