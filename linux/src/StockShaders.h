// XeFG's own shaders, unpacked from a libxess_fg.dll read as a file. None of the dll's code runs for it
#pragma once

#include <compare>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace StockShaders
{
	// A DXIL container by its size and the FNV-1a 64 hash of all of it, as the network port knows them too
	struct Id
	{
		uint32_t size = 0;
		uint64_t hash = 0;
		auto operator<=>(const Id&) const = default;
	};

	using Shaders = std::map<Id, std::vector<uint8_t>>;

	// Id's
	uint64_t HashOf(std::span<const uint8_t> shader);

	// The ones asked for. Empty where one is missing, error then says what
	Shaders Unpack(std::span<const uint8_t> file, std::span<const Id> wanted, std::string& error);
} // namespace StockShaders
