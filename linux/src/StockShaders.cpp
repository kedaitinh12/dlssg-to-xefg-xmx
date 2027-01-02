#include "StockShaders.h"
#include "PortableExecutable.h"

#include "../third_party/zstd/zstddeclib.c"

#include <algorithm>
#include <format>
#include <memory>

using namespace PortableExecutable;

// The dll has its shaders compressed by zstd with one of two dictionaries, which are compressed too. Code hands each to the function that
// unpacks it: the sizes and addresses of the shader and of its dictionary are parameters it writes to the stack, always with the same
// instructions. Frames are kept without zstd's magic number, and DXIL containers without "DXBC", their first four bytes.
// Seen in 1.3.1.78 and 1.3.4.95
namespace
{
	constexpr uint8_t Magic[] = { 0x28, 0xB5, 0x2F, 0xFD };
	constexpr uint8_t Dxbc[] = { 'D', 'X', 'B', 'C' };
	constexpr int Any = -1;
	constexpr int Code[] = {
		0xC7, 0x44, 0x24, 0x28, Any, Any, Any, Any, // mov dword [rsp + 28h], the shader's size in the file
		0xC7, 0x44, 0x24, 0x2C, Any, Any, Any, Any, // and unpacked
		0x48, 0x8D, 0x05, Any, Any, Any, Any,       // lea rax, [its address]
		0x48, 0x89, 0x44, 0x24, 0x30,
		0x48, 0x8D, 0x05, Any, Any, Any, Any,       // the dictionary's
		0x48, 0x89, 0x44, 0x24, 0x38,
		0xC7, 0x44, 0x24, 0x40, Any, Any, Any, Any, // its size unpacked
		0xC7, 0x44, 0x24, 0x44, Any, Any, Any, Any, // and in the file
	};
	constexpr uint32_t Largest = 1 << 22; // of what is unpacked

	struct Zstd
	{
		void operator()(ZSTD_DCtx* context) const { ZSTD_freeDCtx(context); }
		void operator()(ZSTD_DDict* dictionary) const { ZSTD_freeDDict(dictionary); }
	};

	// before: bytes to put in front of the result. Empty if it isn't size bytes
	std::vector<uint8_t> Decompress(ZSTD_DCtx* context, Bytes data, size_t size, const ZSTD_DDict* dictionary, Bytes before)
	{
		std::vector<uint8_t> frame, result(before.begin(), before.end());
		if (data.size() < sizeof(Magic) || memcmp(data.data(), Magic, sizeof(Magic)) != 0)
			frame.assign(std::begin(Magic), std::end(Magic));
		frame.insert(frame.end(), data.begin(), data.end());
		result.resize(before.size() + size);
		const size_t written = ZSTD_decompress_usingDDict(context, result.data() + before.size(), size, frame.data(), frame.size(), dictionary);
		return ZSTD_isError(written) || written != size ? std::vector<uint8_t>() : result;
	}
} // namespace

uint64_t StockShaders::HashOf(Bytes shader)
{
	uint64_t hash = 0xCBF29CE484222325;
	for (const uint8_t byte : shader)
		hash = (hash ^ byte) * 0x100000001B3;
	return hash;
}

StockShaders::Shaders StockShaders::Unpack(Bytes file, std::span<const Id> wanted, std::string& error)
{
	const auto sections = Sections(file);
	if (!sections)
	{
		error = "not a 64-bit dll, or a part of one";
		return {};
	}

	const std::unique_ptr<ZSTD_DCtx, Zstd> context(ZSTD_createDCtx());
	std::map<const uint8_t*, std::unique_ptr<ZSTD_DDict, Zstd>> dictionaries;
	Shaders shaders;

	for (const auto& section : *sections)
	{
		if (!section.code)
			continue;

		const Bytes code = file.subspan(section.offset, section.size);
		const auto matches = [](uint8_t byte, int expected) { return expected == Any || byte == expected; };
		for (auto at = code.begin(); (at = std::search(at, code.end(), std::begin(Code), std::end(Code), matches)) != code.end(); at++)
		{
			const size_t start = size_t(at - code.begin());
			const auto word = [&](size_t offset) { return ReadAt<uint32_t>(code, start + offset); };
			// Relative to the next instruction
			const auto address = [&](size_t offset) { return int64_t(section.address) + start + offset + 4 + int32_t(word(offset)); };
			const uint32_t packed = word(4), size = word(12), dictionarySize = word(44), dictionaryPacked = word(52);

			if (size > Largest || dictionarySize > Largest || std::ranges::none_of(wanted, [&](const Id& id) { return id.size == size + sizeof(Dxbc); }))
				continue;

			const Bytes data = At(file, *sections, address(19), packed), from = At(file, *sections, address(31), dictionaryPacked);
			if (data.empty() || from.empty())
				continue;

			auto& dictionary = dictionaries[from.data()];
			if (!dictionary)
			{
				const auto raw = Decompress(context.get(), from, dictionarySize, nullptr, {});
				if (raw.empty())
					continue;
				dictionary.reset(ZSTD_createDDict(raw.data(), raw.size()));
			}

			auto shader = Decompress(context.get(), data, size, dictionary.get(), Dxbc);
			const Id id{ uint32_t(shader.size()), HashOf(shader) };
			if (std::ranges::find(wanted, id) != wanted.end())
				shaders.try_emplace(id, std::move(shader));
		}
	}

	for (const Id& id : wanted)
		if (!shaders.contains(id))
		{
			error = std::format("its shader {} ({:016x}) isn't in it", id.size, id.hash);
			return {};
		}
	return shaders;
}
