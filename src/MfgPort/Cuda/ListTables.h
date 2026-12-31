#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The command lists' method tables that cuda_route.cpp has its hooks in. From Direct3D 12's 1.619 on each list has one of its own, so every new
// list can bring another address, and a game makes new ones with each new size of its window. Hooks look a table up without a lock, on whatever
// thread records. So a cell never becomes empty again: the one of a list that is gone is given to the next table that would have to go past it.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace xefg_cuda
{
// Record: a default-constructible struct with `std::atomic<void**> table` and `bool gone`. gone: the list that the table was in is destroyed, so no
// thread is in one of its methods any more
template <class Record, size_t Count> class ListTables
{
    static_assert(Count != 0 && (Count & (Count - 1)) == 0 && Count <= 256);

public:
    Record* Find(void** table) noexcept
    {
        if (!table) return nullptr;
        for (size_t n = 0, i = Home(table); n < Count; ++n, i = (i + 1) & (Count - 1))
        {
            void** key = cells[i].table.load(std::memory_order_acquire);
            if (key == table) return &cells[i];
            if (!key) return nullptr;
        }
        return nullptr;
    }

    // For a table that Find doesn't know: a cell on the way that Find goes. The caller fills it, then Put. Null: every list in here is still there.
    // Under the caller's lock, as Put
    Record* Room(void** table) noexcept
    {
        for (size_t n = 0, i = Home(table); n < Count; ++n, i = (i + 1) & (Count - 1))
            if (!cells[i].table.load(std::memory_order_relaxed) || cells[i].gone) return &cells[i];
        return nullptr;
    }
    void Put(Record& cell, void** table) noexcept
    {
        used += !cell.table.load(std::memory_order_relaxed);
        cell.gone = false;
        cell.table.store(table, std::memory_order_release);
    }

    size_t Used() const noexcept { return used; }
    auto begin() noexcept { return cells.begin(); }
    auto end() noexcept { return cells.end(); }

private:
    static size_t Home(void** table) noexcept
    {
        return size_t(((reinterpret_cast<uintptr_t>(table) >> 3) * 0x9E3779B97F4A7C15ull) >> 56) & (Count - 1);
    }

    std::array<Record, Count> cells{};
    size_t used = 0;
};
} // namespace xefg_cuda
