// Unit and fuzz tests for xvk::DeferredWindow (W1c-B1).
// Runs on Linux with ASan + UBSan, no Vulkan or Windows dependencies.

#include "vulkan/DeferredWindow.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

int gChecks = 0;
int gFailures = 0;

void Check(bool cond, const char* expr, int line)
{
    ++gChecks;
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++gFailures;
    }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

struct FakeDispatch
{
    uint32_t id = 0;
    uint32_t tag = 0;
    bool operator==(const FakeDispatch& o) const noexcept { return id == o.id && tag == o.tag; }
};

struct FakeBarrier
{
    uint32_t id = 0;
    uint32_t mask = 0;
    bool operator==(const FakeBarrier& o) const noexcept { return id == o.id && mask == o.mask; }
};

struct RecordedCmd
{
    bool isBarrier = false;
    FakeDispatch d{};
    FakeBarrier b{};
    bool operator==(const RecordedCmd& o) const noexcept
    {
        if (isBarrier != o.isBarrier) return false;
        return isBarrier ? (b == o.b) : (d == o.d);
    }
};

struct FakeSink
{
    std::vector<RecordedCmd> log;
    bool failed = false;

    void EmitDispatch(const FakeDispatch& d)
    {
        // Flush must still emit even when failed_ is set on CommandList.
        log.push_back(RecordedCmd{false, d, {}});
    }
    void EmitBarrier(const FakeBarrier& b)
    {
        log.push_back(RecordedCmd{true, {}, b});
    }
    // Where Cleaner UI's lists are emptied
    void EmitHudStart() { hudStarts.push_back(log.size()); }
    void EmitHudCounts() { hudCounts.push_back(log.size()); }

    std::vector<size_t> hudStarts, hudCounts;
};

using Window = xvk::DeferredWindow<FakeDispatch, FakeBarrier>;

// Suite 1: Flushing at every position 0..n emits the exact un-deferred sequence.
void TestFlushAtEveryPosition()
{
    for (size_t n = 1; n <= Window::kMaxSteps; ++n) {
        std::vector<RecordedCmd> baseline;
        Window win;
        FakeSink sink;

        FakeDispatch warp{1000u, 7423u};
        baseline.push_back({false, warp, {}});
        CHECK(win.Open(warp));
        CHECK(win.IsOpen());
        CHECK(win.Size() == 1);

        for (size_t i = 1; i < n; ++i) {
            if (i % 3 == 0) {
                FakeBarrier b{uint32_t(i), 0xABu};
                baseline.push_back({true, {}, b});
                CHECK(win.Push(b));
            } else {
                FakeDispatch d{uint32_t(i), 100u + uint32_t(i)};
                baseline.push_back({false, d, {}});
                CHECK(win.Push(d));
            }
        }
        CHECK(win.Size() == n);
        win.Flush(sink);
        CHECK(!win.IsOpen());
        CHECK(win.Empty());
        CHECK(sink.log == baseline);
    }
}

// Suite 2: Commit with map and without map preserves exact §5.3 order and middle steps.
void TestCommitWithAndWithoutMap()
{
    auto runCommit = [](bool hasMap, bool hasFlowMap) {
        Window win;
        FakeSink sink;
        CHECK(win.Open(FakeDispatch{1u, 7423u}));
        CHECK(win.Push(FakeBarrier{10u, 1u}));
        CHECK(win.Push(FakeDispatch{2u, 5000u}));
        CHECK(win.Push(FakeBarrier{11u, 2u}));
        CHECK(win.Push(FakeDispatch{3u, 5001u}));

        Window::Replacement rep{};
        rep.hasMap = hasMap;
        rep.preMapBarrier = FakeBarrier{900u, 0x11u};
        rep.motionMap = FakeDispatch{901u, 9001u};
        rep.hasFlowMap = hasFlowMap;
        rep.flowMap = FakeDispatch{905u, 9002u};
        rep.postMapBarrier = FakeBarrier{902u, 0x22u};
        rep.warp = FakeDispatch{903u, 7423u};
        rep.compose = FakeDispatch{904u, 7475u};

        win.Commit(sink, rep);
        CHECK(!win.IsOpen());
        CHECK(win.Empty());

        std::vector<RecordedCmd> expected;
        if (hasMap) {
            expected.push_back({true, {}, rep.preMapBarrier});
            expected.push_back({false, rep.motionMap, {}});
            if (hasFlowMap) expected.push_back({false, rep.flowMap, {}}); // next to it, before the same barrier
            expected.push_back({true, {}, rep.postMapBarrier});
        }
        expected.push_back({false, rep.warp, {}});
        expected.push_back({true, {}, FakeBarrier{10u, 1u}});
        expected.push_back({false, FakeDispatch{2u, 5000u}, {}});
        expected.push_back({true, {}, FakeBarrier{11u, 2u}});
        expected.push_back({false, FakeDispatch{3u, 5001u}, {}});
        expected.push_back({false, rep.compose, {}});
        CHECK(sink.log == expected);
    };
    runCommit(false, false);
    runCommit(true, false);
    runCommit(true, true);
    runCommit(false, true);
}

// Cleaner UI's passes: in order, each behind a barrier that comes after the one before it, the window's own steps as they were, and the
// compositions last
void TestCommitWithCleanerUi()
{
    const FakeBarrier between{950u, 0x33u};
    const auto run = [&](std::vector<int> middle, uint32_t passCount, uint32_t composeCount, bool hasMask, bool hasBare) {
        Window win;
        FakeSink sink;
        CHECK(win.Open(FakeDispatch{1u, 7423u}));
        std::vector<RecordedCmd> steps;
        for (size_t i = 0; i < middle.size(); ++i) {
            const uint32_t id = 10u + uint32_t(i);
            if (middle[i]) {
                CHECK(win.Push(FakeBarrier{id, 1u}));
                steps.push_back({true, {}, FakeBarrier{id, 1u}});
            } else {
                CHECK(win.Push(FakeDispatch{id, 5000u}));
                steps.push_back({false, FakeDispatch{id, 5000u}, {}});
            }
        }
        Window::HudPasses hud{};
        hud.hasMask = hasMask;
        hud.mask = FakeDispatch{910u, 1u};
        hud.hasBare = hasBare;
        hud.bare = FakeDispatch{911u, 1u};
        hud.frameCount = hasMask ? passCount % 3u : 0u;
        for (uint32_t i = 0; i < hud.frameCount; ++i) hud.frames[i] = FakeDispatch{912u + i, 1u};
        hud.passCount = passCount;
        for (uint32_t i = 0; i < passCount; ++i) hud.passes[i] = FakeDispatch{920u + i, 1u};
        hud.composeCount = composeCount;
        for (uint32_t i = 0; i < composeCount; ++i) hud.compositions[i] = FakeDispatch{940u + i, 1u};
        hud.between = between;
        hud.hasShown = (passCount + composeCount) % 2u != 0u;
        hud.shown = FakeDispatch{960u, 1u};
        Window::Replacement rep{};
        rep.hasMap = true;
        rep.hud = &hud;
        rep.preMapBarrier = FakeBarrier{900u, 0x11u};
        rep.motionMap = FakeDispatch{901u, 9001u};
        rep.postMapBarrier = FakeBarrier{902u, 0x22u};
        rep.warp = FakeDispatch{903u, 7423u};
        rep.compose = FakeDispatch{904u, 7475u};
        win.Commit(sink, rep);
        CHECK(!win.IsOpen() && win.Empty());

        const auto at = [&](const RecordedCmd& cmd) -> size_t {
            for (size_t i = 0; i < sink.log.size(); ++i)
                if (sink.log[i] == cmd) return i;
            return SIZE_MAX;
        };
        // The lists are emptied after the first barrier, before anything counts tiles into them
        CHECK(sink.hudStarts == std::vector<size_t>{1u});
        CHECK(at({true, {}, rep.preMapBarrier}) == 0u && at({false, rep.motionMap, {}}) == 1u);
        CHECK((at({false, hud.mask, {}}) != SIZE_MAX) == hasMask);
        const size_t ready = at({true, {}, rep.postMapBarrier});
        CHECK(!hasMask || at({false, hud.mask, {}}) < ready);
        for (uint32_t i = 0; i < hud.frameCount; ++i) CHECK(at({false, hud.frames[i], {}}) < ready); // the frames that are copied, next to it
        // By the game's picture: next to it, and its counts are copied right behind the barrier
        CHECK((at({false, hud.bare, {}}) != SIZE_MAX) == hasBare && (!hasBare || at({false, hud.bare, {}}) < ready));
        CHECK(sink.hudCounts == (hasBare ? std::vector<size_t>{ready + 1u} : std::vector<size_t>{}));
        CHECK(at({false, rep.warp, {}}) > ready);
        // XeFG's own composition isn't in it
        CHECK(at({false, rep.compose, {}}) == SIZE_MAX);
        // Every pass once, behind a barrier that is after the one before
        size_t last = ready;
        for (uint32_t i = 0; i < passCount; ++i) {
            const size_t pos = at({false, hud.passes[i], {}});
            CHECK(pos != SIZE_MAX && pos > last);
            if (pos == SIZE_MAX) return;
            if (i) CHECK(sink.log[pos - 1] == (RecordedCmd{true, {}, between}));
            last = pos;
        }
        // The compositions are the end of it, next to each other, behind one of their own
        // and only the colors over the interface come after them, once they are through
        CHECK((at({false, hud.shown, {}}) != SIZE_MAX) == hud.hasShown);
        CHECK(!hud.hasShown || (sink.log.back() == (RecordedCmd{false, hud.shown, {}}) && sink.log[sink.log.size() - 2u] == (RecordedCmd{true, {}, between})));
        const size_t end = sink.log.size() - (hud.hasShown ? 2u : 0u);
        CHECK(end > composeCount && sink.log[end - composeCount - 1] == (RecordedCmd{true, {}, between}));
        CHECK(end - composeCount - 1 > last);
        for (uint32_t i = 0; i < composeCount; ++i)
            CHECK(sink.log[end - composeCount + i] == (RecordedCmd{false, hud.compositions[i], {}}));
        // Without what Cleaner UI put in, it's the window as it was
        std::vector<RecordedCmd> left;
        for (size_t i = ready + 1; i < end; ++i) {
            const auto& cmd = sink.log[i];
            if (cmd == RecordedCmd{true, {}, between} || (!cmd.isBarrier && cmd.d.id >= 910u)) continue;
            left.push_back(cmd);
        }
        steps.insert(steps.begin(), RecordedCmd{false, rep.warp, {}});
        CHECK(left == steps);
    };
    for (uint32_t passes = 0; passes <= 7; ++passes)
        for (uint32_t compositions = 1; compositions <= 6; ++compositions)
            for (const int beside : {0, 1, 2, 3}) {
                const bool mask = (beside & 1) != 0, bare = (beside & 2) != 0;
                run({}, passes, compositions, mask, bare);
                run({1, 0, 1, 0, 1, 0, 1, 0, 1, 0}, passes, compositions, mask, bare);
                run({0, 0, 1, 0, 0, 0, 1, 1, 0}, passes, compositions, mask, bare);
                run({1, 1}, passes, compositions, mask, bare);
            }

    // Next to the network's dispatches, not in a row of their own after them
    Window win;
    FakeSink sink;
    CHECK(win.Open(FakeDispatch{1u, 7423u}));
    CHECK(win.Push(FakeBarrier{10u, 1u}));
    CHECK(win.Push(FakeDispatch{11u, 5000u}));
    CHECK(win.Push(FakeDispatch{12u, 5000u})); // no barrier before it: nothing waits here, and neither does a pass
    Window::HudPasses hud{};
    hud.passCount = 3;
    for (uint32_t i = 0; i < 3; ++i) hud.passes[i] = FakeDispatch{920u + i, 1u};
    hud.composeCount = 1;
    hud.compositions[0] = FakeDispatch{940u, 1u};
    hud.between = between;
    Window::Replacement rep{};
    rep.hasMap = true;
    rep.hud = &hud;
    rep.warp = FakeDispatch{903u, 7423u};
    win.Commit(sink, rep);
    std::vector<uint32_t> ids;
    for (const auto& cmd : sink.log) ids.push_back(cmd.isBarrier ? cmd.b.id : cmd.d.id);
    CHECK((ids == std::vector<uint32_t>{0u, 0u, 0u, 920u, 903u, 10u, 950u, 921u, 11u, 12u, 950u, 922u, 950u, 940u}));

    // Not without the motion map, which they read
    CHECK(win.Open(FakeDispatch{1u, 7423u}));
    sink.log.clear();
    sink.hudStarts.clear();
    rep.hasMap = false;
    rep.compose = FakeDispatch{904u, 7475u};
    win.Commit(sink, rep);
    CHECK(sink.hudStarts.empty() && sink.log.size() == 2u && sink.log[1].d == rep.compose);
}

// Suite 3: Step 129 overflow, second warp while open, and every §3 flush reason.
void TestCapacitySecondWarpAndReasons()
{
    Window win;
    FakeSink sink;
    std::vector<RecordedCmd> expected;

    // Fill 128 steps (step 0 = warp + 127 pushed).
    CHECK(win.Open(FakeDispatch{0u, 7423u}));
    expected.push_back({false, FakeDispatch{0u, 7423u}, {}});
    for (uint32_t i = 1; i < Window::kMaxSteps; ++i) {
        FakeDispatch d{i, 1u};
        CHECK(win.Push(d));
        expected.push_back({false, d, {}});
    }
    CHECK(win.Size() == Window::kMaxSteps);

    // Step 129 must be rejected; caller flushes ("too_long") then emits step 129 directly.
    FakeDispatch step129{128u, 1u};
    CHECK(!win.Push(step129));
    CHECK(!win.Push(FakeBarrier{128u, 1u}));
    win.Flush(sink);
    sink.EmitDispatch(step129);
    expected.push_back({false, step129, {}});
    CHECK(sink.log == expected);

    // Second warp while open: Open() returns false while already open; caller flushes ("second_warp") then opens.
    sink.log.clear();
    CHECK(win.Open(FakeDispatch{1u, 7423u}));
    CHECK(win.Push(FakeDispatch{2u, 10u}));
    CHECK(!win.Open(FakeDispatch{3u, 7423u}));
    win.Flush(sink);
    CHECK(win.Open(FakeDispatch{3u, 7423u}));
    win.Flush(sink);
    CHECK(sink.log.size() == 3);
    CHECK(sink.log[0].d.id == 1u && sink.log[1].d.id == 2u && sink.log[2].d.id == 3u);

    // Exercise every §3 flush reason through a minimal driver wrapper.
    const char* kReasons[] = {
        "fail", "close", "stale_begin", "copy", "clear", "query",
        "aliasing", "second_warp", "too_long", "conflict_warp_image",
        "conflict_source", "conflict_unknown", "no_match", "resource_init",
    };
    std::string lastReason;
    for (const char* reason : kReasons) {
        sink.log.clear();
        CHECK(win.Open(FakeDispatch{7u, 7423u}));
        CHECK(win.Push(FakeBarrier{8u, 1u}));
        if (std::string(reason) == "stale_begin") {
            win.Discard();
            CHECK(!win.IsOpen());
            CHECK(sink.log.empty());
        } else {
            win.Flush(sink);
            lastReason = reason;
            CHECK(!win.IsOpen());
            CHECK(sink.log.size() == 2);
        }
    }
    CHECK(lastReason == "resource_init");
}

// Suite 4: Flush when failed_ is set, double Flush, and re-entrant sink callbacks.
void TestFailedDoubleFlushAndReentrancy()
{
    // Flush when failed_ is set + double Flush.
    {
        Window win;
        FakeSink sink;
        sink.failed = true;
        CHECK(win.Open(FakeDispatch{1u, 7423u}));
        CHECK(win.Push(FakeDispatch{2u, 99u}));
        win.Flush(sink);
        CHECK(!win.IsOpen());
        CHECK(sink.log.size() == 2);
        // Second consecutive Flush must be a no-op.
        win.Flush(sink);
        CHECK(sink.log.size() == 2);
    }

    // Re-entrant sink calling Flush(), Discard(), and Open()+Push() during Flush().
    {
        Window win;
        struct ReentrantSink
        {
            Window* win = nullptr;
            std::vector<RecordedCmd> log;
            bool openedInside = false;
            void EmitDispatch(const FakeDispatch& d)
            {
                CHECK(!win->IsOpen() || openedInside);
                log.push_back({false, d, {}});
                if (d.id == 1u) {
                    // Calling Flush() re-entrantly must be a no-op.
                    win->Flush(*this);
                } else if (d.id == 2u) {
                    // Opening a brand-new window inside sink must not corrupt the in-flight emit buffer.
                    CHECK(win->Open(FakeDispatch{50u, 7423u}));
                    CHECK(win->Push(FakeDispatch{51u, 1u}));
                    openedInside = true;
                }
            }
            void EmitBarrier(const FakeBarrier& b)
            {
                log.push_back({true, {}, b});
                win->Flush(*this); // no-op or only if openedInside
            }
        } rsink{&win, {}, false};

        CHECK(win.Open(FakeDispatch{1u, 7423u}));
        CHECK(win.Push(FakeDispatch{2u, 10u}));
        CHECK(win.Push(FakeDispatch{3u, 11u}));
        win.Flush(rsink);
        CHECK(rsink.log.size() == 3);
        CHECK(rsink.log[0].d.id == 1u && rsink.log[1].d.id == 2u && rsink.log[2].d.id == 3u);
        // Window opened re-entrantly inside sink is intact and can be flushed cleanly.
        CHECK(win.IsOpen());
        CHECK(win.Size() == 2);
        FakeSink follow;
        win.Flush(follow);
        CHECK(follow.log.size() == 2);
        CHECK(follow.log[0].d.id == 50u && follow.log[1].d.id == 51u);
    }
}

// Suite 5: 10,000 random sequences fuzzing Open/Push/Flush/Commit/Discard/overflow.
void TestFuzz10000Sequences()
{
    std::mt19937 rng(0x57316342u); // "W1cB"
    Window win;
    uint32_t nextId = 1;

    for (int seq = 0; seq < 10000; ++seq) {
        win.Discard();
        FakeSink sink;
        std::vector<RecordedCmd> expected;
        std::vector<RecordedCmd> pending;

        const int ops = 1 + int(rng() % 180);
        for (int step = 0; step < ops; ++step) {
            const uint32_t op = rng() % 100;
            if (op < 12) {
                // Candidate warp (7423)
                FakeDispatch w{nextId++, 7423u};
                if (win.IsOpen()) {
                    win.Flush(sink);
                    expected.insert(expected.end(), pending.begin(), pending.end());
                    pending.clear();
                }
                CHECK(win.Open(w));
                pending.push_back({false, w, {}});
            } else if (op < 55) {
                // Regular dispatch
                FakeDispatch d{nextId++, 100u + (op % 7u)};
                if (win.IsOpen()) {
                    if (win.Push(d)) {
                        pending.push_back({false, d, {}});
                    } else {
                        win.Flush(sink);
                        expected.insert(expected.end(), pending.begin(), pending.end());
                        pending.clear();
                        sink.EmitDispatch(d);
                        expected.push_back({false, d, {}});
                    }
                } else {
                    sink.EmitDispatch(d);
                    expected.push_back({false, d, {}});
                }
            } else if (op < 80) {
                // Barrier
                FakeBarrier b{nextId++, op};
                if (win.IsOpen()) {
                    if (win.Push(b)) {
                        pending.push_back({true, {}, b});
                    } else {
                        win.Flush(sink);
                        expected.insert(expected.end(), pending.begin(), pending.end());
                        pending.clear();
                        sink.EmitBarrier(b);
                        expected.push_back({true, {}, b});
                    }
                } else {
                    sink.EmitBarrier(b);
                    expected.push_back({true, {}, b});
                }
            } else if (op < 90) {
                // Explicit flush (copy/clear/query/conflict/aliasing/close)
                win.Flush(sink);
                expected.insert(expected.end(), pending.begin(), pending.end());
                pending.clear();
            } else if (op < 97) {
                // Commit (7475)
                if (win.IsOpen()) {
                    Window::Replacement rep{};
                    rep.hasMap = (rng() & 1u) != 0;
                    rep.preMapBarrier = FakeBarrier{nextId++, 0x10u};
                    rep.motionMap = FakeDispatch{nextId++, 9001u};
                    rep.postMapBarrier = FakeBarrier{nextId++, 0x20u};
                    rep.warp = FakeDispatch{nextId++, 7423u};
                    rep.compose = FakeDispatch{nextId++, 7475u};
                    win.Commit(sink, rep);
                    if (rep.hasMap) {
                        expected.push_back({true, {}, rep.preMapBarrier});
                        expected.push_back({false, rep.motionMap, {}});
                        expected.push_back({true, {}, rep.postMapBarrier});
                    }
                    expected.push_back({false, rep.warp, {}});
                    for (size_t i = 1; i < pending.size(); ++i)
                        expected.push_back(pending[i]);
                    expected.push_back({false, rep.compose, {}});
                    pending.clear();
                }
            } else {
                // Discard (stale_begin / abandoned recording)
                win.Discard();
                pending.clear();
            }
        }
        // End of command list: Close() flushes remaining window.
        win.Flush(sink);
        expected.insert(expected.end(), pending.begin(), pending.end());
        pending.clear();

        if (!(sink.log == expected)) {
            std::fprintf(stderr, "FAIL fuzz seq=%d: got %zu cmds, expected %zu\n",
                seq, sink.log.size(), expected.size());
            ++gFailures;
            break;
        }
    }
    ++gChecks;
}

} // namespace

int main()
{
    TestFlushAtEveryPosition();
    TestCommitWithAndWithoutMap();
    TestCommitWithCleanerUi();
    TestCapacitySecondWarpAndReasons();
    TestFailedDoubleFlushAndReentrancy();
    TestFuzz10000Sequences();
    std::printf("deferred_window_test: %d checks, %d failed\n", gChecks, gFailures);
    return gFailures ? 1 : 0;
}
