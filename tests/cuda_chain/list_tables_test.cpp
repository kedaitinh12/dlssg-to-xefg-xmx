// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/MfgPort/Cuda/ListTables.h by itself: lists come and go, each with a table at another address, as a game's do when its window changes, while other
// threads look tables up as the hooks do. No Direct3D: what it does with its addresses on Windows is in tests/xmx/vtable_hooks_test.cpp
#include "../../src/MfgPort/Cuda/ListTables.h"

#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace
{
int failed = 0;
void Check(const char* what, bool ok, const std::string& how = {})
{
    std::printf("%-100s %s%s%s\n", what, ok ? "passed" : "FAILED", how.empty() ? "" : ": ", how.c_str());
    failed += !ok;
}

struct Record
{
    std::atomic<void**> table{};
    bool gone{};
    std::atomic<uintptr_t> original{}; // atomic for the test's readers alone
};
using Tables = xefg_cuda::ListTables<Record, 256>;

void** At(uintptr_t n) { return reinterpret_cast<void**>(0x1000 + n * 0x40 + 0x5C8); }
uintptr_t Of(void** table) { return reinterpret_cast<uintptr_t>(table) ^ 0x5555; }

bool Adopt(Tables& all, void** table)
{
    Record* r = all.Find(table);
    const bool added = !r;
    if (added && !(r = all.Room(table))) return false;
    r->original = Of(table);
    if (added) all.Put(*r, table);
    r->gone = false;
    return true;
}
} // namespace

int main()
{
    {
        Tables all;
        size_t held = 0;
        for (uintptr_t i = 0; i < 256; ++i) held += Adopt(all, At(i * 7));
        Check("as many lists as there are cells", held == 256 && all.Used() == 256, std::to_string(held));
        Check("one more is refused, and those that are there stay", !Adopt(all, At(9999)) && all.Find(At(7 * 255)) && !all.Find(At(9999)) && !all.Find(nullptr));
        all.Find(At(70))->gone = true;
        Check("where one is gone it has its place", Adopt(all, At(9999)) && all.Find(At(9999)) && !all.Find(At(70)) && all.Used() == 256);
        bool rest = true;
        for (uintptr_t i = 0; i < 256; ++i) rest = rest && (i == 10 || all.Find(At(i * 7)));
        Check("and the others are found as before", rest);
    }

    // Twelve lists at a time, the oldest four of them replaced with every new size of the window
    Tables all;
    std::vector<std::atomic<void**>> live(12);
    std::atomic<bool> done = false;
    std::atomic<uint64_t> wrong = 0, looked = 0;
    std::vector<std::thread> threads;
    for (int n = 0; n < 3; ++n)
        threads.emplace_back([&, n] {
            // A list is only recorded into while it's there: one that went during the look doesn't count
            for (size_t i = n; !done.load(std::memory_order_relaxed); ++i)
            {
                auto& at = live[i % live.size()];
                void** const table = at.load(std::memory_order_acquire);
                if (!table) continue;
                const Record* const r = all.Find(table);
                const uintptr_t original = r ? r->original.load(std::memory_order_relaxed) : 0;
                if (at.load(std::memory_order_acquire) != table) continue;
                wrong += original != Of(table);
                ++looked;
            }
        });
    std::mt19937_64 random(1);
    std::set<void**> seen;
    size_t refused = 0;
    constexpr int Sizes = 20000;
    for (int size = 0; size < Sizes; ++size)
        for (int k = 0; k < 4; ++k)
        {
            auto& at = live[size_t(size * 4 + k) % live.size()];
            if (void** const old = at.exchange(nullptr)) all.Find(old)->gone = true;
            void** table = nullptr;
            // Mostly another address, now and then one that was there before
            do table = At(random() % (size % 16 ? 1u << 20 : 64u));
            while ([&] { for (auto& l : live) if (l.load() == table) return true; return false; }());
            seen.insert(table);
            if (Adopt(all, table)) at.store(table, std::memory_order_release);
            else ++refused;
        }
    // Only what is at an address now counts: `at` empty tells the threads that the list is gone before its cell is given away
    done = true;
    for (auto& t : threads) t.join();
    Check("20000 sizes of the window, no list is refused", refused == 0, std::to_string(seen.size()) + " addresses, " + std::to_string(all.Used()) + " cells");
    Check("before this 128 addresses were the end", seen.size() > 128);
    Check("each look finds the list's own methods", wrong == 0 && looked > 0, std::to_string(looked) + " looks, " + std::to_string(wrong) + " wrong");
    std::printf("== %d failed\n", failed);
    return failed ? 1 : 0;
}
