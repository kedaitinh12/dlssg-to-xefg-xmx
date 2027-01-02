// The little of a Windows dll's format that reading one as a file takes
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

namespace PortableExecutable
{
	using Bytes = std::span<const uint8_t>;

	struct Section
	{
		uint32_t address = 0; // where it is once the dll is loaded
		uint32_t offset = 0;  // and in the file
		uint32_t size = 0;    // there
		bool code = false;
	};

	template <class T> T ReadAt(Bytes data, size_t at)
	{
		T value;
		memcpy(&value, data.data() + at, sizeof(value));
		return value;
	}

	// A 64-bit dll's sections. Each is all in the file, so what is found in one needs no more tests
	inline std::optional<std::vector<Section>> Sections(Bytes file)
	{
		constexpr size_t DosHeader = 64, FileHeader = 24, SectionHeader = 40;
		constexpr uint32_t Executable = 0x20000000;
		if (file.size() < DosHeader || ReadAt<uint16_t>(file, 0) != 0x5A4D) // MZ
			return std::nullopt;

		const uint64_t headers = ReadAt<uint32_t>(file, 60);
		if (headers + FileHeader + 2 > file.size() || ReadAt<uint32_t>(file, headers) != 0x4550 || // PE
			ReadAt<uint16_t>(file, headers + 4) != 0x8664 || ReadAt<uint16_t>(file, headers + FileHeader) != 0x20B) // x86-64, both
			return std::nullopt;

		const size_t count = ReadAt<uint16_t>(file, headers + 6);
		const uint64_t table = headers + FileHeader + ReadAt<uint16_t>(file, headers + 20);
		if (table + count * SectionHeader > file.size())
			return std::nullopt;

		std::vector<Section> sections;
		for (size_t i = 0; i < count; i++)
		{
			const size_t at = table + i * SectionHeader;
			const Section section{ ReadAt<uint32_t>(file, at + 12), ReadAt<uint32_t>(file, at + 20), ReadAt<uint32_t>(file, at + 16),
				(ReadAt<uint32_t>(file, at + 36) & Executable) != 0 };
			if (uint64_t(section.offset) + section.size > file.size())
				return std::nullopt;
			sections.push_back(section);
		}
		return sections;
	}

	// What is at an address of the loaded dll, size bytes, empty where that isn't in one section
	inline Bytes At(Bytes file, const std::vector<Section>& sections, int64_t address, uint64_t size)
	{
		for (const auto& section : sections)
			if (address >= section.address && address + size <= uint64_t(section.address) + section.size)
				return file.subspan(size_t(section.offset + (address - section.address)), size_t(size));
		return {};
	}
} // namespace PortableExecutable
