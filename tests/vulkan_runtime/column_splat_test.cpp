#include "vulkan/ColumnSplatPolicy.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>

namespace
{

int g_failures = 0;
int g_checks = 0;

void Check(bool ok, const char* msg, int line)
{
    ++g_checks;
    if (!ok)
    {
        ++g_failures;
        if (g_failures <= 25)
            std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    }
}

#define CHECK(cond) Check((cond), #cond, __LINE__)
#define CHECK_STR(a, b) Check(std::strcmp((a), (b)) == 0, #a " == " #b, __LINE__)

using namespace xvk_columns;

void TestExtendClear()
{
    KnownGridTable tbl;
    const BufferKey k{0x1000, 0};
    const uint32_t w = 1205, h = 678;
    const uint64_t stock = StockBytes(w, h);
    const uint64_t col = ColumnBytes(w, h);
    const uint64_t full = 29491200ull;

    // Unknown buffer -> unchanged
    CHECK(ExtendClear(tbl, k, stock, 0, full) == stock);

    tbl.Learn({k, w, h, full, full});

    // Normal exact-grid clear -> extended to ColumnBytes
    uint64_t gridOut = 0;
    CHECK(ExtendClear(tbl, k, stock, 0, full, &gridOut) == col);
    CHECK(gridOut == stock);

    // Non-zero fill value -> unchanged
    CHECK(ExtendClear(tbl, k, stock, 1u, full) == stock);

    // Range < StockBytes (partial clear) -> unchanged
    CHECK(ExtendClear(tbl, k, stock - 8, 0, full) == stock - 8);

    // Range already >= ColumnBytes -> unchanged
    CHECK(ExtendClear(tbl, k, col, 0, full) == col);
    CHECK(ExtendClear(tbl, k, full, 0, full) == full);

    // readRange too small -> unchanged
    tbl.Learn({k, w, h, stock, full});
    CHECK(ExtendClear(tbl, k, stock, 0, full) == stock);

    // resourceSize too small -> unchanged
    tbl.Learn({k, w, h, full, full});
    CHECK(ExtendClear(tbl, k, stock, 0, col - 1) == stock);

    // offset + col > resourceSize -> unchanged
    const BufferKey kOff{0x2000, full - col + 8};
    tbl.Learn({kOff, w, h, full, full});
    CHECK(ExtendClear(tbl, kOff, stock, 0, full) == stock);

    // EraseBuffer removes entries for destroyed VkBuffer
    tbl.EraseBuffer(k.buffer);
    CHECK(tbl.Find(k) == nullptr);
    CHECK(tbl.Find(kOff) != nullptr);
}

void TestCheckSplatReasons()
{
    KnownGridTable tbl;
    const BufferKey k{0x1000, 0};
    const uint32_t w = 1280, h = 720;
    tbl.Learn({k, w, h, ColumnBytes(w, h) + 64, ColumnBytes(w, h) + 64});

    SplatCheckInput base{};
    base.enabled = true;
    base.suspended = false;
    base.opticalActive = true;
    base.programReady = true;
    base.undoneStreak = 0;
    base.pushWords = 10;
    base.inW = w;
    base.inH = h;
    base.outW = w;
    base.outH = h;
    base.key = k;
    base.clearedBytes = ColumnBytes(w, h);
    base.groupX = (w + 7) / 8;
    base.groupY = (h + 7) / 8;
    base.groupZ = 1;
    base.windowOpen = false;

    auto d = CheckSplat(base, tbl);
    CHECK(d.ok);
    CHECK_STR(d.reason, "ok");

    { auto in = base; in.enabled = false; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "off"); }
    { auto in = base; in.suspended = true; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "suspended"); }
    { auto in = base; in.opticalActive = false; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "no_optical"); }
    { auto in = base; in.programReady = false; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "no_program"); }
    { auto in = base; in.undoneStreak = kMaxUndone; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "undone"); }
    { auto in = base; in.mapped = false; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "not_mapped"); }
    { auto in = base; in.mapped = false; in.undoneStreak = kMaxUndone; d = CheckSplat(in, tbl); CHECK_STR(d.reason, "undone"); }
    { auto in = base; in.pushWords = 9; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "push_size"); }
    { auto in = base; in.inW = w / 2; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "grid_scale"); }
    { auto in = base; in.outW = 0; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "grid_scale"); }
    { auto in = base; in.key = {0x9999, 0}; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "not_learned"); }
    { auto in = base; in.inW = in.outW = 640; in.inH = in.outH = 360; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "not_learned"); }
    { auto in = base; in.clearedBytes = StockBytes(w, h); d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "not_cleared"); }
    { auto in = base; in.groupX = (w + 7) / 8 - 1; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "groups"); }
    { auto in = base; in.groupZ = 2; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "groups"); }
    { auto in = base; in.windowOpen = true; d = CheckSplat(in, tbl); CHECK(!d.ok); CHECK_STR(d.reason, "window_open"); }
}

// Fuzz simulation modeled on Delta-FG medidor/pruebas/columns.cpp (§2.4).
enum class Mutation : uint8_t
{
    None = 0,
    SkipUndoOnReader,
    SkipUndoOnCopy,
    SkipUndoOnPartialClear,
    SkipUndoOnCloseColumnar,
    SkipUndoOnWarpFlush,
};

struct FuzzResult
{
    int invariantViolations = 0;
    uint64_t colSplats = 0;
    uint64_t stockSplats = 0;
    uint64_t colMaps = 0;
    uint64_t stockMaps = 0;
    uint64_t undos = 0;
    uint64_t staleTrips = 0;
};

FuzzResult RunFuzz(int numRuns, int evalsPerRun, Mutation mut)
{
    enum class Content { Junk, Clear, Stock, Column };
    struct BufModel
    {
        Content what = Content::Junk;
        uint64_t clearBytes = 0;
        uint32_t w = 0, h = 0;
        int frame = -1;
        bool writeNoBarrier = false;
    };

    std::mt19937 rng(0xC01051A7u);
    auto pick = [&](uint32_t n) -> uint32_t { return rng() % n; };

    FuzzResult res{};
    constexpr uint64_t kBufHandle = 0x7000;
    constexpr uint64_t kFullSize = 200ull * 120ull * 8ull;
    const BufferKey kKey{kBufHandle, 0};

    for (int run = 0; run < numRuns; ++run)
    {
        BufModel mem{};
        KnownGridTable known;
        std::unordered_set<uint64_t> deviceColumnar;
        uint32_t undoneStreak = 0;
        bool staleDisabled = false;
        uint32_t w = 100 + pick(50);
        uint32_t h = 60 + pick(40);
        const bool wholeClear = pick(2) != 0;
        bool enabled = (pick(8) != 0);
        const bool programReady = (pick(20) != 0);
        const int trouble = static_cast<int>(pick(4)); // 0 = calm game

        uint64_t runColSplats = 0;
        int frame = 0;

        auto barrier = [&]() { mem.writeNoBarrier = false; };

        auto emitUndo = [&](ListTracker& list, uint32_t sw, uint32_t sh) {
            list.BeginUndo();
            barrier();
            // FillBuffer(0) + barrier + Stock splat + barrier
            mem.what = Content::Clear;
            mem.clearBytes = ColumnBytes(sw, sh);
            mem.writeNoBarrier = false;
            mem.what = Content::Stock;
            mem.w = sw;
            mem.h = sh;
            mem.frame = frame;
            mem.writeNoBarrier = false;
            deviceColumnar.erase(kBufHandle);
            ++undoneStreak;
            ++res.undos;
        };

        auto checkReaderOrCopy = [&](ListTracker& list, bool isCopy, uint32_t sw, uint32_t sh, SplatLayout layout) {
            if (list.NeedsUndoForBuffer(kBufHandle, layout))
            {
                const bool skip = (isCopy && mut == Mutation::SkipUndoOnCopy) ||
                                  (!isCopy && mut == Mutation::SkipUndoOnReader);
                if (!skip)
                    emitUndo(list, sw, sh);
            }
            else if (layout == SplatLayout::Stock && deviceColumnar.count(kBufHandle))
            {
                // Cross-list read of columnar buffer -> stale_read disables feature
                staleDisabled = true;
                ++res.staleTrips;
                // Model treats this as external violation only if device had un-cleared columnar data
                // (in real runtime, caller would have to fall back / not have left cross-list reader)
                deviceColumnar.erase(kBufHandle);
                mem.what = Content::Stock; // reset model after trip
                mem.w = sw; mem.h = sh; mem.frame = frame;
            }
        };

        for (int ev = 0; ev < evalsPerRun; ++ev)
        {
            ++frame;
            if (trouble && pick(6) == 0)
            {
                w = 100 + pick(50);
                h = 60 + pick(40);
            }
            if (trouble == 3 && pick(9) == 0)
                enabled = !enabled;
            const bool suspended = (trouble == 2 && pick(9) == 0);
            const bool opticalActive = !(trouble == 2 && pick(9) == 0);

            ListTracker list;
            bool windowOpen = false;
            uint32_t savedSplatW = w, savedSplatH = h;

            auto clearBuf = [&](uint64_t offset, uint64_t range, uint32_t val) {
                const BufferKey ck{kBufHandle, offset};
                if (list.OnBeforeClear(ck, range))
                {
                    if (mut != Mutation::SkipUndoOnPartialClear)
                        emitUndo(list, savedSplatW, savedSplatH);
                }
                if (mem.writeNoBarrier)
                    ++res.invariantViolations;
                uint64_t actualRange = range;
                if (enabled && !suspended && !staleDisabled)
                    actualRange = ExtendClear(known, ck, range, val, kFullSize);
                if (offset == 0 && val == 0)
                {
                    if (mem.what != Content::Clear)
                        mem.clearBytes = 0;
                    mem.what = Content::Clear;
                    mem.clearBytes = std::max(mem.clearBytes, actualRange);
                    deviceColumnar.erase(kBufHandle);
                }
                else
                {
                    // Partial clear on Column buffer without undo leaves corrupted Column!
                    if (mem.what == Content::Column)
                        ++res.invariantViolations;
                    mem.what = Content::Junk;
                    mem.clearBytes = 0;
                }
                mem.writeNoBarrier = true;
                list.OnAfterClear(ck, actualRange, val);
            };

            // 1. Clear splat buffer
            clearBuf(0, wholeClear ? kFullSize : StockBytes(w, h), 0);
            barrier();
            if (trouble && pick(12) == 0)
            {
                // Double clear or partial clear
                clearBuf(0, StockBytes(w, h), 0);
                barrier();
            }

            // 2. Splat dispatch
            SplatCheckInput sc{};
            sc.enabled = enabled && !staleDisabled;
            sc.suspended = suspended;
            sc.opticalActive = opticalActive;
            sc.programReady = programReady;
            sc.undoneStreak = undoneStreak;
            sc.pushWords = 10;
            sc.inW = w; sc.inH = h; sc.outW = w; sc.outH = h;
            sc.key = kKey;
            sc.clearedBytes = list.ClearedBytesFor(kKey);
            sc.groupX = (w + 7) / 8; sc.groupY = (h + 7) / 8; sc.groupZ = 1;
            sc.windowOpen = windowOpen;

            const Decision dec = CheckSplat(sc, known);
            if (dec.ok)
            {
                if (mem.what != Content::Clear || mem.clearBytes < ColumnBytes(w, h) || mem.writeNoBarrier)
                    ++res.invariantViolations;
                mem.what = Content::Column;
                mem.w = w; mem.h = h; mem.frame = frame;
                mem.writeNoBarrier = true;
                savedSplatW = w; savedSplatH = h;
                list.OnColumnSplatEmitted(kKey, w, h);
                ++res.colSplats;
                ++runColSplats;
            }
            else
            {
                if (mem.what != Content::Clear || mem.clearBytes < StockBytes(w, h) || mem.writeNoBarrier)
                    ++res.invariantViolations;
                mem.what = Content::Stock;
                mem.w = w; mem.h = h; mem.frame = frame;
                mem.writeNoBarrier = true;
                list.InvalidateClear(kBufHandle);
                ++res.stockSplats;
            }
            barrier();

            // 3. Occasional odd reader / copy / partial clear before warp
            if (trouble && pick(5) == 0)
            {
                const uint32_t kind = pick(3);
                if (kind == 0)
                {
                    // Strange shader reads splat buffer
                    checkReaderOrCopy(list, false, savedSplatW, savedSplatH, SplatLayout::Stock);
                    if (mem.what != Content::Stock || mem.writeNoBarrier)
                        ++res.invariantViolations;
                }
                else if (kind == 1)
                {
                    // CopyResource / CopyBufferRegion on splat buffer
                    checkReaderOrCopy(list, true, savedSplatW, savedSplatH, SplatLayout::Stock);
                    if (mem.what != Content::Stock || mem.writeNoBarrier)
                        ++res.invariantViolations;
                }
                else
                {
                    // Partial clear at non-zero offset
                    clearBuf(64, 128, 0);
                    barrier();
                    // Re-clear + stock splat so warp has valid data
                    clearBuf(0, StockBytes(w, h), 0);
                    barrier();
                    mem.what = Content::Stock; mem.w = w; mem.h = h; mem.frame = frame;
                }
            }

            // 4. Warp + composition window commit, flush, or list closes before any warp
            const bool skipWarpInList = (trouble != 0 && pick(10) == 0);
            const bool commitMap = !skipWarpInList && opticalActive && (!trouble || pick(4) != 0);
            if (!skipWarpInList)
            {
            if (commitMap)
            {
                const bool useColMap = list.CanReadAsColumns(kKey, w, h) && programReady;
                if (useColMap)
                {
                    if (mem.what != Content::Column || mem.frame != frame || mem.w != w || mem.h != h || mem.writeNoBarrier)
                        ++res.invariantViolations;
                    list.OnColumnsConsumed();
                    undoneStreak = 0;
                    ++res.colMaps;
                }
                else
                {
                    checkReaderOrCopy(list, false, savedSplatW, savedSplatH, SplatLayout::Stock);
                    if (mem.what != Content::Stock || mem.frame != frame || mem.w != w || mem.h != h || mem.writeNoBarrier)
                        ++res.invariantViolations;
                    ++res.stockMaps;
                }
                known.Learn({kKey, w, h, kFullSize, kFullSize});
            }
            else
            {
                // Window flush -> stock warp reads splat buffer
                if (list.NeedsUndoForBuffer(kBufHandle, SplatLayout::Stock))
                {
                    if (mut != Mutation::SkipUndoOnWarpFlush)
                        emitUndo(list, savedSplatW, savedSplatH);
                }
                if (mem.what != Content::Stock || mem.writeNoBarrier)
                    ++res.invariantViolations;
            }

            }
            // 5. Occasional second reader after commit
            if (trouble && pick(8) == 0)
            {
                checkReaderOrCopy(list, false, savedSplatW, savedSplatH, SplatLayout::Stock);
                if (mem.what != Content::Stock || mem.writeNoBarrier)
                    ++res.invariantViolations;
            }

            // 6. Close command list
            BufferKey markDev{};
            if (list.OnClose(&markDev))
            {
                if (mut != Mutation::SkipUndoOnCloseColumnar)
                    emitUndo(list, savedSplatW, savedSplatH);
                else if (mem.what == Content::Column)
                    ++res.invariantViolations; // closed while Columnar without undo!
            }
            else if (markDev.Valid())
            {
                deviceColumnar.insert(markDev.buffer);
            }

            // 7. Occasional second command list reading buffer after close
            if (trouble && pick(10) == 0 && deviceColumnar.count(kBufHandle))
            {
                staleDisabled = true;
                ++res.staleTrips;
                deviceColumnar.erase(kBufHandle);
            }
        }

        // Invariant 5: calm game uses ColumnSplat from frame 2 onward
        if (mut == Mutation::None && trouble == 0 && enabled && programReady && !staleDisabled)
        {
            if (runColSplats != uint64_t(evalsPerRun - 1))
                ++res.invariantViolations;
        }
    }

    return res;
}

} // namespace

// Once the map has read the columns the list may forget them without XeFG's splat; before that it may not.
static void TestDropConsumed()
{
    using namespace xvk_columns;
    const BufferKey key{0x77, 0};
    ListTracker t{};
    BufferKey dropped{};
    CHECK(!t.DropConsumed(&dropped));
    t.OnColumnSplatEmitted(key, 100, 50);
    CHECK(!t.DropConsumed(&dropped));
    CHECK(t.state == ListState::Columnar);
    t.OnColumnsConsumed();
    CHECK(t.DropConsumed(&dropped));
    CHECK(dropped == key && t.state == ListState::Idle);
    CHECK(!t.CanReadAsColumns(key, 100, 50));
    CHECK(!t.OnClose(&dropped) && !dropped.Valid());
}

// Pairs that don't go by the motion map for a while: one splat is undone, not kMaxUndone of them, and the feature is back with the
// first pair that does. Follows what xvk::Device keeps (NoteColumnSplatEmitted, NoteColumnSplatUndone, NoteColumnSplatMapped).
void TestWaitsForMappedAfterUndo()
{
    struct Run { uint32_t undone; uint32_t splats; bool capped; };
    const auto run = [](bool gate) {
        KnownGridTable tbl;
        const BufferKey k{0x1000, 0};
        const uint32_t w = 320, h = 180;
        tbl.Learn({k, w, h, ColumnBytes(w, h), ColumnBytes(w, h)});
        SplatCheckInput in{};
        in.enabled = in.opticalActive = in.programReady = true;
        in.pushWords = 10;
        in.inW = in.outW = w;
        in.inH = in.outH = h;
        in.key = k;
        in.clearedBytes = ColumnBytes(w, h);
        in.groupX = (w + 7) / 8;
        in.groupY = (h + 7) / 8;
        in.groupZ = 1;

        uint32_t streak = 0;
        bool mapped = true;
        bool undoneSinceEmit = false;
        Run r{};
        for (int pair = 0; pair < 60; ++pair)
        {
            const bool goesByMap = pair < 5 || pair >= 40;
            in.undoneStreak = streak;
            in.mapped = !gate || mapped;
            const bool splat = CheckSplat(in, tbl).ok;
            if (splat)
            {
                if (!undoneSinceEmit)
                    streak = 0;
                undoneSinceEmit = false;
                ++r.splats;
            }
            if (goesByMap)
                mapped = true;
            else if (splat)
            {
                undoneSinceEmit = true;
                mapped = false;
                ++streak;
                ++r.undone;
            }
        }
        r.capped = streak >= kMaxUndone;
        return r;
    };
    const Run with = run(true);
    CHECK(with.undone == 1u);
    CHECK(!with.capped);
    CHECK(with.splats == 5u + 1u + 19u);
    const Run without = run(false);
    CHECK(without.undone == kMaxUndone && without.capped);
}

int main()
{
    TestDropConsumed();
    TestWaitsForMappedAfterUndo();
    TestExtendClear();
    TestCheckSplatReasons();

    // >= 100k evaluations fuzz (3000 runs x 40 evals = 120,000 evaluations)
    const FuzzResult mainFuzz = RunFuzz(3000, 40, Mutation::None);
    CHECK(mainFuzz.invariantViolations == 0);
    CHECK(mainFuzz.colSplats > 20000);
    CHECK(mainFuzz.colMaps > 15000);
    CHECK(mainFuzz.undos > 100);

    // Mutation tests: dropping each undo branch MUST be caught by the fuzz invariants
    const Mutation muts[] = {
        Mutation::SkipUndoOnReader,
        Mutation::SkipUndoOnCopy,
        Mutation::SkipUndoOnPartialClear,
        Mutation::SkipUndoOnCloseColumnar,
        Mutation::SkipUndoOnWarpFlush,
    };
    const char* mutNames[] = {
        "SkipUndoOnReader",
        "SkipUndoOnCopy",
        "SkipUndoOnPartialClear",
        "SkipUndoOnCloseColumnar",
        "SkipUndoOnWarpFlush",
    };
    for (size_t i = 0; i < 5; ++i)
    {
        const FuzzResult mr = RunFuzz(400, 40, muts[i]);
        if (mr.invariantViolations == 0)
        {
            std::fprintf(stderr, "FAIL: mutation %s was NOT caught by fuzz harness!\n", mutNames[i]);
            ++g_failures;
        }
        ++g_checks;
    }

    std::printf("column_splat_test: %d checks, %d failed (fuzz 120k evals: colSplats=%llu stockSplats=%llu colMaps=%llu stockMaps=%llu undos=%llu staleTrips=%llu)\n",
                g_checks, g_failures,
                static_cast<unsigned long long>(mainFuzz.colSplats),
                static_cast<unsigned long long>(mainFuzz.stockSplats),
                static_cast<unsigned long long>(mainFuzz.colMaps),
                static_cast<unsigned long long>(mainFuzz.stockMaps),
                static_cast<unsigned long long>(mainFuzz.undos),
                static_cast<unsigned long long>(mainFuzz.staleTrips));
    return g_failures == 0 ? 0 : 1;
}
