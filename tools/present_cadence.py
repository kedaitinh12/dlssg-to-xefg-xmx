#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""How evenly the frames of a game come out, from PresentMon's CSV files.

The menu's "Measure features" can't see the Presents of games on DLSS Frame Generation (Streamline makes them on its own), so
those take PresentMon. The formulas are the ones of src/Timing/CadencePolicy.h:

  uneven   mean of |d - D| / D in percent. d: time between two frames in a row, D: its mean over the MULT frames around it.
           0 is perfectly even. 7, 1, 4, 4 ms at 4x is 37.5, at the same FPS as 4, 4, 4, 4.
  p50 p95 p99   of the times between frames, in ms.

One run:      python present_cadence.py --mult 4 run.csv
Compare:      python present_cadence.py --mult 4 off1.csv on1.csv on2.csv off2.csv
              (off, on, on, off: same scene, about 30 s each, V-Sync and FPS cap off)
"""
import argparse
import csv
import math
import sys

MAX_GAP_MS = 100.0

# In order of preference: what the screen showed, then what the game presented. Lower case: the names changed between versions.
DISPLAY_COLUMNS = ("msbetweendisplaychange", "displayedtime")
PRESENT_COLUMNS = ("msbetweenpresents", "frametime")


def percentile(values, q):
    if not values:
        return 0.0
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def uneven(intervals, mult):
    """(uneven in percent, intervals behind it). Longer intervals than MAX_GAP_MS part the run."""
    runs = [[]]
    for d in intervals:
        if d > MAX_GAP_MS:
            runs.append([])
        else:
            runs[-1].append(d)
    total, used = 0.0, 0
    for d in runs:
        n = len(d)
        if mult < 2 or n < 3 * mult - 2:
            continue
        first = mult - 1
        count = (n - 2 * first) // mult * mult
        window = [sum(d[k:k + mult]) / mult for k in range(n - mult + 1)]
        for i in range(first, first + count):
            mean = sum(window[i + 1 - mult:i + 1]) / mult
            if mean > 0.0:
                total += abs(d[i] - mean) / mean
                used += 1
    return (100.0 * total / used if used else 0.0), used


def number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def read(path):
    """(intervals in ms, name of the column they are from, whether it is what the screen showed)"""
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        sys.exit(f"{path}: no frames")
    names = [c.strip().lower() for c in rows[0]]
    at = {name: i for i, name in enumerate(names)}

    def cell(row, name):
        i = at.get(name)
        return row[i].strip() if i is not None and i < len(row) else ""

    # A capture without a filter also holds the desktop and overlays: take the swap chain with the most frames
    groups = {}
    for row in rows[1:]:
        if row:
            groups.setdefault((cell(row, "application"), cell(row, "processid"), cell(row, "swapchainaddress")), []).append(row)
    key, chosen = max(groups.items(), key=lambda kv: len(kv[1]))
    if len(groups) > 1:
        print(f"{path}: {len(groups)} swap chains, taking {key[0] or '?'} {key[2]} with {len(chosen)} frames", file=sys.stderr)

    for columns, shown in ((DISPLAY_COLUMNS, True), (PRESENT_COLUMNS, False)):
        for name in columns:
            if name not in at:
                continue
            values = [number(cell(row, name)) for row in chosen if cell(row, "dropped") != "1"]
            values = [v for v in values if v is not None and v > 0.0]
            if values:
                return values, rows[0][at[name]].strip(), shown
    sys.exit(f"{path}: none of the columns {', '.join(DISPLAY_COLUMNS + PRESENT_COLUMNS)}")


def measure(path, mult):
    intervals, column, shown = read(path)
    if not shown:
        print(f"{path}: no display times, using {column}. With flip metering these say nothing about the screen.", file=sys.stderr)
    kept = [d for d in intervals if d <= MAX_GAP_MS]
    value, used = uneven(intervals, mult)
    return {
        "frames": len(intervals),
        "gaps": len(intervals) - len(kept),
        "fps": 1000.0 * len(kept) / sum(kept) if kept else 0.0,
        "uneven": value if used else float("nan"),
        "p50": percentile(kept, 0.50),
        "p95": percentile(kept, 0.95),
        "p99": percentile(kept, 0.99),
    }


def line(name, r):
    return (f"{name}: frames={r['frames']:.0f} fps={r['fps']:.1f} uneven={r['uneven']:.1f}% p50={r['p50']:.3f} p95={r['p95']:.3f} "
            f"p99={r['p99']:.3f} ms gaps={r['gaps']:.0f}")


def check(path):
    """tests/vulkan_runtime/cadence_cases.txt, which ab_policy_test.cpp reads too: both have to give its numbers"""
    count = 0
    with open(path, encoding="utf-8") as f:
        for text in f:
            text = text.split("#")[0].strip()
            if not text:
                continue
            mult, intervals, expected = (part.split() for part in text.split("|"))
            intervals = [float(x) for x in intervals]
            value, used = uneven(intervals, int(mult[0]))
            kept = [d for d in intervals if d <= MAX_GAP_MS]
            got = [value, used, percentile(kept, 0.50), percentile(kept, 0.95), percentile(kept, 0.99)]
            for a, b in zip(got, (float(x) for x in expected), strict=True):
                if abs(a - b) > 1e-6:
                    sys.exit(f"{path}: {text}\n  got {got}")
            count += 1
    if count == 0:
        sys.exit(f"{path}: no cases")
    print(f"present_cadence --check: {count} cases ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mult", type=int, default=4, choices=range(2, 7), help="frames shown per real frame (4x: 4)")
    parser.add_argument("--check", metavar="CASES", help=argparse.SUPPRESS)
    parser.add_argument("files", nargs="*", help="one CSV, or four in the order off on on off")
    args = parser.parse_args()
    if args.check:
        check(args.check)
        return
    if not args.files:
        parser.error("no CSV file")

    results = [measure(path, args.mult) for path in args.files]
    for path, r in zip(args.files, results):
        print(line(path, r))
    if len(results) == 4:
        off, on = (results[0], results[3]), (results[1], results[2])
        for name in ("fps", "uneven", "p99"):
            a, b = (sum(r[name] for r in side) / 2.0 for side in (off, on))
            spread = max(abs(off[0][name] - off[1][name]), abs(on[0][name] - on[1][name]))
            print(f"{name}: off {a:.3f} -> on {b:.3f} ({b - a:+.3f}); two runs of the same setting differ by up to {spread:.3f}")


if __name__ == "__main__":
    main()
