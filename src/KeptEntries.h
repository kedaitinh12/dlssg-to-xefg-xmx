// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// What stays of the things that are kept from one start to the next when there is no more room: what this start has used, then what the last ones
// have. Every update of XeFG or the mod brings new ones, which would find the place taken by old ones that nobody asks for again.
// An entry has a `used`, which is false as it comes from the file.

#include <algorithm>
#include <cstddef>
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

} // namespace KeptEntries
