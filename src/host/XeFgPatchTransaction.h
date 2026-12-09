#pragma once

// Transactional in-memory patch installer/restorer adapted from
// Magpie Experimental 0.7.1 (SAOG0721/Magpie, XeSSFGPatchTransaction.h / XeSSFGCompatibility.h),
// GPL-3.0 licensed, see NOTICE.md.
//
// Guarantees all-or-nothing byte patching:
//   1. Every site is preflighted (module ownership, committed executable page, exact original bytes)
//      before a single byte is modified.
//   2. If any write or readback verification fails, every modified site (including the failed site)
//      is rolled back in reverse order.
//   3. If rollback itself fails, PatchResult::Poisoned is returned so the caller permanently disables
//      further host XeFG sessions for the remainder of the process lifetime.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
#endif

namespace XeFgHost
{
struct Patch
{
	uint32_t rva = 0;
	uint32_t size = 0;
	std::array<uint8_t, 16> original{};
	std::array<uint8_t, 16> replacement{};
	uint32_t protection = 0;
	const char* name = nullptr;
};

enum class PatchResult : uint8_t
{
	Success = 0,
	Rejected = 1,
	RolledBack = 2,
	Poisoned = 3,
};

template <class Backend>
PatchResult InstallPatches(std::span<Patch> patches, Backend& backend) noexcept
{
	for (auto& patch : patches)
	{
		if (!backend.Preflight(patch))
			return PatchResult::Rejected;
	}
	for (size_t i = 0; i < patches.size(); ++i)
	{
		if (backend.Write(patches[i], false))
			continue;
		bool restored = true;
		for (size_t j = i + 1; j > 0; --j)
			restored &= backend.Write(patches[j - 1], true);
		return restored ? PatchResult::RolledBack : PatchResult::Poisoned;
	}
	return PatchResult::Success;
}

template <class Backend>
bool RestorePatches(std::span<const Patch> patches, Backend& backend) noexcept
{
	bool restored = true;
	for (size_t j = patches.size(); j > 0; --j)
		restored &= backend.Write(patches[j - 1], true);
	return restored;
}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
struct Win32ImageBackend
{
	uint8_t* base = nullptr;
	uint32_t imageSize = 0;

	bool Preflight(Patch& patch) const noexcept
	{
		if (!base || !patch.size || patch.size > 16 || patch.rva > imageSize ||
			patch.size > imageSize - patch.rva)
			return false;
		MEMORY_BASIC_INFORMATION info{};
		if (VirtualQuery(base + patch.rva, &info, sizeof(info)) != sizeof(info) ||
			info.AllocationBase != base || info.State != MEM_COMMIT || info.Type != MEM_IMAGE ||
			(info.Protect != PAGE_EXECUTE_READ && info.Protect != PAGE_EXECUTE_WRITECOPY) ||
			reinterpret_cast<uintptr_t>(base + patch.rva + patch.size) >
				reinterpret_cast<uintptr_t>(info.BaseAddress) + info.RegionSize)
			return false;
		patch.protection = info.Protect;
		return std::memcmp(base + patch.rva, patch.original.data(), patch.size) == 0;
	}

	bool Write(const Patch& patch, bool restore) const noexcept
	{
		if (!base || !patch.size || patch.size > 16)
			return false;
		auto* address = base + patch.rva;
		DWORD previous = 0;
		if (!VirtualProtect(address, patch.size, PAGE_EXECUTE_READWRITE, &previous))
			return false;
		const auto& bytes = restore ? patch.original : patch.replacement;
		std::memcpy(address, bytes.data(), patch.size);
		const bool flushed = FlushInstructionCache(GetCurrentProcess(), address, patch.size) != FALSE;
		// On Wine/Proton, writing a copy-on-write PAGE_EXECUTE_WRITECOPY page privatizes it to PAGE_EXECUTE_READ.
		const DWORD restoreProtect = (patch.protection == PAGE_EXECUTE_WRITECOPY)
			? PAGE_EXECUTE_READ
			: patch.protection;
		DWORD ignored = 0;
		const bool protectedAgain = VirtualProtect(address, patch.size, restoreProtect, &ignored) != FALSE;
		MEMORY_BASIC_INFORMATION info{};
		const bool queried = VirtualQuery(address, &info, sizeof(info)) == sizeof(info);
		const bool protectMatches = queried &&
			(info.Protect == restoreProtect || info.Protect == patch.protection);
		return flushed && protectedAgain && protectMatches &&
			std::memcmp(address, bytes.data(), patch.size) == 0;
	}
};
#endif
} // namespace XeFgHost
