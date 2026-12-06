#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace xefg_wmma
{
inline constexpr std::size_t kMinCommandListVtableSlots = 60;  // ID3D12GraphicsCommandList
inline constexpr std::size_t kMaxCommandListVtableSlots = 86;  // ID3D12GraphicsCommandList10
inline constexpr std::uint32_t kMaxCommandListInterfaceVersion = 10;

// Exact vtable slot counts from d3d12.h (IUnknown[3] + ID3D12Object[4] + ID3D12DeviceChild[1]
// + ID3D12CommandList[1] + ID3D12GraphicsCommandList[51] = 60, plus incremental methods for 1..10).
inline constexpr std::size_t CommandListVtableMethodCount(std::uint32_t interfaceVersion) noexcept
{
    constexpr std::array<std::size_t, 11> kCounts{
        60, // ID3D12GraphicsCommandList
        66, // ID3D12GraphicsCommandList1  (+6)
        67, // ID3D12GraphicsCommandList2  (+1)
        68, // ID3D12GraphicsCommandList3  (+1)
        77, // ID3D12GraphicsCommandList4  (+9)
        79, // ID3D12GraphicsCommandList5  (+2)
        80, // ID3D12GraphicsCommandList6  (+1)
        81, // ID3D12GraphicsCommandList7  (+1)
        82, // ID3D12GraphicsCommandList8  (+1)
        84, // ID3D12GraphicsCommandList9  (+2)
        86, // ID3D12GraphicsCommandList10 (+2)
    };
    return interfaceVersion < kCounts.size() ? kCounts[interfaceVersion] : kCounts.back();
}

inline constexpr const char* CommandListInterfaceName(std::uint32_t interfaceVersion) noexcept
{
    constexpr std::array<const char*, 11> kNames{
        "ID3D12GraphicsCommandList",
        "ID3D12GraphicsCommandList1",
        "ID3D12GraphicsCommandList2",
        "ID3D12GraphicsCommandList3",
        "ID3D12GraphicsCommandList4",
        "ID3D12GraphicsCommandList5",
        "ID3D12GraphicsCommandList6",
        "ID3D12GraphicsCommandList7",
        "ID3D12GraphicsCommandList8",
        "ID3D12GraphicsCommandList9",
        "ID3D12GraphicsCommandList10",
    };
    return interfaceVersion < kNames.size() ? kNames[interfaceVersion] : kNames.back();
}

// RAII guard that swaps a COM object's vptr to a shadow vtable for the duration of a scope
// and unconditionally restores the original vptr on exit (normal return, early error, or exception).
struct ScopedVptrSwap
{
    void*** slot{};
    void** original{};

    ScopedVptrSwap() noexcept = default;
    ScopedVptrSwap(void* comObject, void** shadowTable) noexcept
    {
        if (comObject && shadowTable)
        {
            slot = reinterpret_cast<void***>(comObject);
            original = *slot;
            *slot = shadowTable;
        }
    }
    ScopedVptrSwap(const ScopedVptrSwap&) = delete;
    ScopedVptrSwap& operator=(const ScopedVptrSwap&) = delete;
    ~ScopedVptrSwap() noexcept { Restore(); }

    void Restore() noexcept
    {
        if (slot)
        {
            *slot = original;
            slot = nullptr;
        }
    }
    bool Active() const noexcept { return slot != nullptr; }
};

// Writers hold the install mutex. Shadow tables are immutable once published and never freed.
template<class Originals, std::size_t Capacity = 4, std::size_t MaxShadowSlots = kMaxCommandListVtableSlots>
struct RecordingTableRegistry
{
    enum class State { Installing, Ready, Collision };
    struct Entry
    {
        Originals original{};
        std::array<void*, MaxShadowSlots> shadow{};
        std::size_t methodCount{};
        std::uint32_t interfaceVersion{};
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

    template<class Pred>
    std::size_t FindReady(void** table, Pred&& match) const noexcept
    {
        for (std::size_t i = 0; i < Capacity; ++i)
        {
            if (entries[i].table.load(std::memory_order_acquire) == table &&
                entries[i].state.load(std::memory_order_acquire) == State::Ready &&
                match(entries[i]))
            {
                return i;
            }
        }
        return Capacity;
    }

    bool IsShadowTable(const void* candidate) const noexcept
    {
        if (!candidate)
            return false;
        for (std::size_t i = 0; i < Capacity; ++i)
            if (entries[i].state.load(std::memory_order_acquire) == State::Ready &&
                entries[i].shadow.data() == candidate)
                return true;
        return false;
    }
};
}
