// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// What stays of the things that are kept from one start to the next when there is no more room: what this start has used, then what the last ones
// have. Every update of XeFG or the mod brings new ones, which would find the place taken by old ones that nobody asks for again.
// An entry has a `used`, which is false as it comes from the file.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace KeptEntries
{

// The order a file has: what this start has used is before the rest, which stays in the order it had
template <class Entry> void UsedFirst(std::vector<Entry>& entries)
{
	std::stable_partition(entries.begin(), entries.end(), [](const Entry& entry) { return entry.used; });
}

// Room for one more: the last of the unused ones goes. False: every one is used
template <class Entry> bool MakeRoom(std::vector<Entry>& entries, size_t most)
{
	if (entries.size() < most)
		return true;
	const auto it = std::find_if(entries.rbegin(), entries.rend(), [](const Entry& entry) { return !entry.used; });
	if (it == entries.rend())
		return false;
	entries.erase(std::next(it).base());
	return true;
}

// The root signature alone of the bytes that one is made from, which may be a whole shader that has it in it. XeFG makes some from two shaders with the
// same one, Windows gives it the same object both times, and which of the two was the last differs from start to start: by the whole bytes the pipelines
// weren't found again. The bytes as they are where there is nothing to be found
inline std::span<const uint8_t> RootPart(std::span<const uint8_t> bytes) noexcept
{
	const auto word = [&](size_t at) {
		uint32_t value = 0u;
		if (at + 4u <= bytes.size())
			std::memcpy(&value, bytes.data() + at, 4u);
		return value;
	};
	constexpr uint32_t kContainer = 0x43425844u, kRoot = 0x30535452u; // "DXBC", "RTS0"
	constexpr size_t kParts = 32u;
	if (bytes.size() < kParts || word(0u) != kContainer)
		return bytes;
	const uint32_t parts = word(28u);
	for (uint32_t i = 0u; i < parts && kParts + 4u * i + 4u <= bytes.size(); ++i)
	{
		const size_t at = word(kParts + 4u * i);
		if (at + 8u > bytes.size() || word(at) != kRoot)
			continue;
		const size_t size = word(at + 4u);
		if (size != 0u && size <= bytes.size() - at - 8u)
			return bytes.subspan(at + 8u, size);
	}
	return bytes;
}

} // namespace KeptEntries
