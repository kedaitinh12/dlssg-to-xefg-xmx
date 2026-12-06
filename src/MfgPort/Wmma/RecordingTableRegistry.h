#pragma once
#include <array>
#include <atomic>
#include <cstddef>

namespace xefg_wmma
{
// Writers hold the install mutex. Entries stay alive while any patched COM table can call us.
template<class Originals, std::size_t Capacity = 4>
struct RecordingTableRegistry
{
    enum class State { Installing, Ready, Collision };
    struct Entry
    {
        Originals original{};
        std::atomic<void**> table{};
        std::atomic<State> state{State::Installing};
    };
    std::array<Entry, Capacity> entries{};

    std::size_t Find(void** table) const noexcept
    {
        for (std::size_t i = 0; i < Capacity; ++i)
            if (entries[i].table.load(std::memory_order_acquire) == table)
                return i;
        return Capacity;
    }
};
}
