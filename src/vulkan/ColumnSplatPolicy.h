#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace xvk_columns
{

inline constexpr uint32_t kMaxUndone = 8;
inline constexpr uint32_t kMaxKnown = 8;
inline constexpr uint32_t kSplatPushWords = 10;

constexpr uint64_t StockBytes(uint32_t w, uint32_t h) noexcept
{
    return uint64_t(w) * uint64_t(h) * 8ull;
}

constexpr uint64_t ColumnBytes(uint32_t w, uint32_t h) noexcept
{
    return (uint64_t(w) + 1ull) * uint64_t(h) * 8ull;
}

enum class SplatLayout : uint8_t
{
    Stock = 0,
    Columns = 1,
};

enum class ListState : uint8_t
{
    Idle = 0,
    Columnar = 1,
    Consumed = 2,
};

struct BufferKey
{
    uint64_t buffer = 0;
    uint64_t offset = 0;

    constexpr bool Valid() const noexcept { return buffer != 0; }
    constexpr bool operator==(const BufferKey& o) const noexcept = default;
};

struct KnownGrid
{
    BufferKey key{};
    uint32_t w = 0;
    uint32_t h = 0;
    uint64_t readRange = 0;
    uint64_t resourceSize = 0;
};

struct Decision
{
    bool ok = false;
    const char* reason = "off";
};

// Fixed-capacity table of splat buffers learned from committed W1c motion-map windows.
struct KnownGridTable
{
    KnownGrid entries[kMaxKnown]{};
    uint32_t count = 0;
    uint32_t nextEvict = 0;

    void Clear() noexcept
    {
        count = 0;
        nextEvict = 0;
    }

    const KnownGrid* Find(BufferKey key) const noexcept
    {
        if (!key.Valid())
            return nullptr;
        for (uint32_t i = 0; i < count; ++i)
        {
            if (entries[i].key == key)
                return &entries[i];
        }
        return nullptr;
    }

    void Learn(const KnownGrid& g) noexcept
    {
        if (!g.key.Valid() || g.w == 0 || g.h == 0)
            return;
        for (uint32_t i = 0; i < count; ++i)
        {
            if (entries[i].key == g.key)
            {
                entries[i] = g;
                return;
            }
        }
        if (count < kMaxKnown)
        {
            entries[count++] = g;
        }
        else
        {
            entries[nextEvict % kMaxKnown] = g;
            nextEvict = (nextEvict + 1u) % kMaxKnown;
        }
    }

    void EraseBuffer(uint64_t buffer) noexcept
    {
        if (buffer == 0)
            return;
        uint32_t out = 0;
        for (uint32_t i = 0; i < count; ++i)
        {
            if (entries[i].key.buffer != buffer)
                entries[out++] = entries[i];
        }
        count = out;
        if (nextEvict >= kMaxKnown)
            nextEvict = 0;
    }
};

// §2.1: Extend XeFG's exact-grid ClearUav to cover the extra column (W+1)*H*8.
inline uint64_t ExtendClear(const KnownGridTable& known, BufferKey key, uint64_t range,
                            uint32_t value, uint64_t resourceSize,
                            uint64_t* outGridBytes = nullptr) noexcept
{
    const KnownGrid* g = known.Find(key);
    if (!g || g->w == 0 || g->h == 0)
        return range;
    const uint64_t stock = StockBytes(g->w, g->h);
    const uint64_t col = ColumnBytes(g->w, g->h);
    if (outGridBytes)
        *outGridBytes = stock;
    if (value != 0u)
        return range;
    if (range < stock || range >= col)
        return range;
    if (col > g->readRange)
        return range;
    if (col > resourceSize || key.offset > resourceSize - col)
        return range;
    return col;
}

struct SplatCheckInput
{
    bool enabled = false;
    bool suspended = false;
    bool opticalActive = false;
    bool programReady = false;
    uint32_t undoneStreak = 0;
    bool mapped = true; // false from an undo until a pair goes by the motion map up to its composition again
    uint32_t pushWords = 0;
    uint32_t inW = 0;
    uint32_t inH = 0;
    uint32_t outW = 0;
    uint32_t outH = 0;
    BufferKey key{};
    uint64_t clearedBytes = 0;
    uint32_t groupX = 0;
    uint32_t groupY = 0;
    uint32_t groupZ = 0;
    bool windowOpen = false;
};

// §2.2: Exact ordered decision check for replacing 4004B/4000B with ColumnSplat.
inline Decision CheckSplat(const SplatCheckInput& in, const KnownGridTable& known) noexcept
{
    if (!in.enabled)
        return {false, "off"};
    if (in.suspended)
        return {false, "suspended"};
    if (!in.opticalActive)
        return {false, "no_optical"};
    if (!in.programReady)
        return {false, "no_program"};
    if (in.undoneStreak >= kMaxUndone)
        return {false, "undone"};
    if (!in.mapped)
        return {false, "not_mapped"};
    if (in.pushWords < kSplatPushWords)
        return {false, "push_size"};
    if (in.inW == 0 || in.inH == 0 || in.inW != in.outW || in.inH != in.outH)
        return {false, "grid_scale"};
    const KnownGrid* g = known.Find(in.key);
    if (!g || g->w != in.outW || g->h != in.outH)
        return {false, "not_learned"};
    if (in.clearedBytes < ColumnBytes(in.outW, in.outH))
        return {false, "not_cleared"};
    const uint32_t needX = (in.outW + 7u) / 8u;
    const uint32_t needY = (in.outH + 7u) / 8u;
    if (in.groupX < needX || in.groupY < needY || in.groupZ != 1u)
        return {false, "groups"};
    if (in.windowOpen)
        return {false, "window_open"};
    return {true, "ok"};
}

// §2.3: Per-command-list ColumnSplat state machine.
struct ListTracker
{
    ListState state = ListState::Idle;
    BufferKey activeKey{};
    uint32_t activeW = 0;
    uint32_t activeH = 0;
    uint64_t activeColBytes = 0;

    BufferKey clearedKey{};
    uint64_t clearedBytes = 0;

    void Reset() noexcept
    {
        state = ListState::Idle;
        activeKey = {};
        activeW = 0;
        activeH = 0;
        activeColBytes = 0;
        clearedKey = {};
        clearedBytes = 0;
    }

    uint64_t ClearedBytesFor(BufferKey key) const noexcept
    {
        return (key.Valid() && key == clearedKey) ? clearedBytes : 0ull;
    }

    void InvalidateClear(uint64_t buffer) noexcept
    {
        if (buffer != 0 && clearedKey.buffer == buffer)
        {
            clearedKey = {};
            clearedBytes = 0;
        }
    }

    // Call before executing a ClearUav on (key, range, value).
    // Sets *needUndo = true if a partial clear hits the active columnar buffer.
    bool OnBeforeClear(BufferKey key, uint64_t range) noexcept
    {
        if (state != ListState::Idle && key.buffer == activeKey.buffer)
        {
            if (key.offset == activeKey.offset && range >= StockBytes(activeW, activeH))
            {
                state = ListState::Idle;
                activeKey = {};
                activeW = 0;
                activeH = 0;
                activeColBytes = 0;
                return false;
            }
            return true; // partial clear -> caller must UndoColumns first
        }
        return false;
    }

    void OnAfterClear(BufferKey key, uint64_t range, uint32_t value) noexcept
    {
        if (value == 0u && key.Valid())
        {
            if (clearedKey == key)
                clearedBytes = std::max(clearedBytes, range);
            else
            {
                clearedKey = key;
                clearedBytes = range;
            }
        }
        else
        {
            InvalidateClear(key.buffer);
        }
    }

    void OnColumnSplatEmitted(BufferKey key, uint32_t w, uint32_t h) noexcept
    {
        state = ListState::Columnar;
        activeKey = key;
        activeW = w;
        activeH = h;
        activeColBytes = ColumnBytes(w, h);
        InvalidateClear(key.buffer);
    }

    bool CanReadAsColumns(BufferKey key, uint32_t w, uint32_t h) const noexcept
    {
        return state != ListState::Idle && key == activeKey && w == activeW && h == activeH;
    }

    void OnColumnsConsumed() noexcept
    {
        if (state == ListState::Columnar)
            state = ListState::Consumed;
    }

    // Read by the motion map and nobody else's business any more: back to Idle without XeFG's splat. False if it wasn't read.
    bool DropConsumed(BufferKey* dropped) noexcept
    {
        if (state != ListState::Consumed)
            return false;
        if (dropped)
            *dropped = activeKey;
        BeginUndo();
        return true;
    }

    bool NeedsUndoForBuffer(uint64_t buffer, SplatLayout layout) const noexcept
    {
        return state != ListState::Idle && buffer != 0 && buffer == activeKey.buffer &&
               layout != SplatLayout::Columns;
    }

    // Must be called BEFORE re-emitting stock splat during UndoColumns (§3.4).
    void BeginUndo() noexcept
    {
        state = ListState::Idle;
        activeKey = {};
        activeW = 0;
        activeH = 0;
        activeColBytes = 0;
        clearedKey = {};
        clearedBytes = 0;
    }

    // §2.3 & §3.5: Close transition.
    // Returns true if UndoColumns must run (was Columnar); otherwise sets outMarkDevice if was Consumed.
    bool OnClose(BufferKey* outMarkDevice) noexcept
    {
        if (outMarkDevice)
            *outMarkDevice = {};
        if (state == ListState::Columnar)
            return true;
        if (state == ListState::Consumed)
        {
            if (outMarkDevice)
                *outMarkDevice = activeKey;
            state = ListState::Idle;
            activeKey = {};
            activeW = 0;
            activeH = 0;
            activeColBytes = 0;
        }
        return false;
    }
};

} // namespace xvk_columns
