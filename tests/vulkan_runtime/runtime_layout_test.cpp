#include <Windows.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "MfgPort/RuntimeLayout.h"

namespace
{
constexpr uint32_t kImageSize = 0x20000;
constexpr uint32_t kTextRva = 0x1000;
constexpr uint32_t kTextSize = 0x4000;
constexpr uint32_t kRdataRva = 0x10000;
constexpr uint32_t kRdataSize = 0x1000;
constexpr uint32_t kExportRva = 0x1020;

alignas(4096) uint8_t gFakeImage[kImageSize]{};
HMODULE gFakeModule = reinterpret_cast<HMODULE>(gFakeImage);
bool gHookExportOutsideImage = false;
bool gOriginalExportThrows = false;
int gTrampolineCalls = 0;

const uint8_t kOriginalPrologue[16] = {
	0x48, 0x89, 0x5C, 0x24, 0x08, 0x48, 0x89, 0x74,
	0x24, 0x10, 0x57, 0x48, 0x83, 0xEC, 0x20, 0x90
};

struct VersionOut
{
	uint16_t major, minor, patch, build;
};

int __cdecl FakeTrampolineGetVersion(VersionOut* v)
{
	++gTrampolineCalls;
	if (!v)
		return -1;
	v->major = 1;
	v->minor = 3;
	v->patch = 1;
	v->build = 78;
	return 0;
}

void BuildFakePeImage()
{
	std::memset(gFakeImage, 0, sizeof(gFakeImage));
	auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*>(gFakeImage);
	dos->e_magic = IMAGE_DOS_SIGNATURE;
	dos->e_lfanew = 0x80;

	auto* nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(gFakeImage + dos->e_lfanew);
	nt->Signature = IMAGE_NT_SIGNATURE;
	nt->FileHeader.Machine = IMAGE_FILE_MACHINE_AMD64;
	nt->FileHeader.NumberOfSections = 2;
	nt->FileHeader.SizeOfOptionalHeader = sizeof(IMAGE_OPTIONAL_HEADER64);
	nt->OptionalHeader.Magic = IMAGE_NT_OPTIONAL_HDR64_MAGIC;
	nt->OptionalHeader.SizeOfImage = kImageSize;

	const uint32_t rtRva = kRdataRva;
	nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION].VirtualAddress = rtRva;
	nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION].Size = sizeof(RUNTIME_FUNCTION);

	auto* sections = reinterpret_cast<IMAGE_SECTION_HEADER*>(gFakeImage + dos->e_lfanew + sizeof(IMAGE_NT_HEADERS64));
	std::memcpy(sections[0].Name, ".text\0\0\0", 8);
	sections[0].VirtualAddress = kTextRva;
	sections[0].Misc.VirtualSize = kTextSize;
	sections[0].Characteristics = IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ;

	std::memcpy(sections[1].Name, ".rdata\0\0", 8);
	sections[1].VirtualAddress = kRdataRva;
	sections[1].Misc.VirtualSize = kRdataSize;
	sections[1].Characteristics = IMAGE_SCN_MEM_READ;

	auto* rf = reinterpret_cast<RUNTIME_FUNCTION*>(gFakeImage + rtRva);
	rf->BeginAddress = kTextRva;
	rf->EndAddress = kTextRva + 0x100;
	rf->UnwindData = 0;

	// Simulate MinHook jmp stub (0xE9 ...) overwriting the export entry in memory.
	gFakeImage[kExportRva + 0] = 0xE9;
	gFakeImage[kExportRva + 1] = 0x12;
	gFakeImage[kExportRva + 2] = 0x34;
	gFakeImage[kExportRva + 3] = 0x56;
	gFakeImage[kExportRva + 4] = 0x78;
}
} // namespace

// Stub Win32 APIs used by RuntimeLayout.h
HANDLE GetCurrentProcess() { return nullptr; }
FARPROC GetProcAddress(HMODULE module, const char* name)
{
	if (module != gFakeModule || !name)
		return nullptr;
	if (std::strcmp(name, "xefgSwapChainGetVersion") == 0)
	{
		if (gHookExportOutsideImage)
			return reinterpret_cast<FARPROC>(&FakeTrampolineGetVersion);
		return reinterpret_cast<FARPROC>(gFakeImage + kExportRva);
	}
	return nullptr;
}

SIZE_T WINAPI VirtualQuery(LPCVOID lpAddress, MEMORY_BASIC_INFORMATION* lpBuffer, SIZE_T dwLength)
{
	if (!lpBuffer || dwLength < sizeof(MEMORY_BASIC_INFORMATION))
		return 0;
	const uintptr_t addr = reinterpret_cast<uintptr_t>(lpAddress);
	const uintptr_t base = reinterpret_cast<uintptr_t>(gFakeImage);
	if (addr < base || addr >= base + kImageSize)
		return 0;
	lpBuffer->BaseAddress = reinterpret_cast<PVOID>(base);
	lpBuffer->AllocationBase = reinterpret_cast<PVOID>(base);
	lpBuffer->RegionSize = kImageSize;
	lpBuffer->State = MEM_COMMIT;
	lpBuffer->Protect = PAGE_EXECUTE_READ;
	lpBuffer->Type = MEM_IMAGE;
	return sizeof(MEMORY_BASIC_INFORMATION);
}

BOOL ReadProcessMemory(HANDLE, LPCVOID lpBaseAddress, LPVOID lpBuffer, SIZE_T nSize, SIZE_T* lpNumberOfBytesRead)
{
	const uintptr_t addr = reinterpret_cast<uintptr_t>(lpBaseAddress);
	const uintptr_t base = reinterpret_cast<uintptr_t>(gFakeImage);
	if (addr < base || addr + nSize > base + kImageSize)
		return FALSE;
	std::memcpy(lpBuffer, reinterpret_cast<const void*>(addr), nSize);
	if (lpNumberOfBytesRead)
		*lpNumberOfBytesRead = nSize;
	return TRUE;
}

namespace XeFgHost
{
FARPROC OriginalXeFgExport(HMODULE module, const char* name) noexcept
{
	if (module == gFakeModule && name && std::strcmp(name, "xefgSwapChainGetVersion") == 0)
	{
		if (gOriginalExportThrows)
			return nullptr;
		// Intentionally return a trampoline pointer OUTSIDE gFakeImage.
		return reinterpret_cast<FARPROC>(&FakeTrampolineGetVersion);
	}
	return GetProcAddress(module, name);
}

void RestoreHookedBytes(uintptr_t addr, void* buf, size_t n) noexcept
{
	if (!buf || n == 0)
		return;
	const uintptr_t hookStart = reinterpret_cast<uintptr_t>(gFakeImage + kExportRva);
	const uintptr_t hookEnd = hookStart + sizeof(kOriginalPrologue);
	const uintptr_t readStart = addr;
	const uintptr_t readEnd = addr + n;
	const uintptr_t overlapStart = (readStart > hookStart) ? readStart : hookStart;
	const uintptr_t overlapEnd = (readEnd < hookEnd) ? readEnd : hookEnd;
	if (overlapStart < overlapEnd)
	{
		std::memcpy(
			static_cast<uint8_t*>(buf) + (overlapStart - readStart),
			kOriginalPrologue + (overlapStart - hookStart),
			static_cast<size_t>(overlapEnd - overlapStart));
	}
}
} // namespace XeFgHost

int main()
{
	BuildFakePeImage();

	// 1. Export hooked: GetProcAddress is inside image, OriginalXeFgExport returns trampoline outside image.
	// Discover must pass fg_feature_identity (only failing later at witness matching on our dummy .text).
	gHookExportOutsideImage = false;
	gOriginalExportThrows = false;
	gTrampolineCalls = 0;
	bool threwSignatureMismatch = false;
	try
	{
		(void)xess_layout::Discover(gFakeModule, true);
	}
	catch (const std::runtime_error& e)
	{
		const std::string msg = e.what();
		assert(msg.find("fg_feature_identity") == std::string::npos);
		assert(msg.find("fg_layout_not_supported") != std::string::npos);
		threwSignatureMismatch = true;
	}
	assert(threwSignatureMismatch);
	assert(gTrampolineCalls == 1);

	// 2. Negative check: GetProcAddress outside image must still reject with fg_feature_identity.
	gHookExportOutsideImage = true;
	bool threwIdentity = false;
	try
	{
		(void)xess_layout::Discover(gFakeModule, true);
	}
	catch (const std::runtime_error& e)
	{
		assert(std::string(e.what()) == "fg_feature_identity");
		threwIdentity = true;
	}
	assert(threwIdentity);

	// 3. Image::Read must restore hooked prologue bytes via XeFgHost::RestoreHookedBytes.
	xess_layout::Image image(gFakeModule);
	uint8_t readBuf[16]{};
	assert(image.Read(kExportRva, readBuf, sizeof(readBuf)));
	assert(std::memcmp(readBuf, kOriginalPrologue, sizeof(kOriginalPrologue)) == 0);

	std::printf("runtime_layout_test: PASS\n");
	return 0;
}
