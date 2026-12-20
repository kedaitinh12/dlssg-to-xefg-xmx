#!/usr/bin/env python3
"""
analyze_v17r130_run.py — Tự động kiểm chứng & tổng hợp số đo Windows/GPU cho v17r130 Preview Sync.

Cách dùng:
  1. Kiểm tra 1 lượt đo (thư mục chứa OptiScaler.log, dlssg_to_xefg_intel_is_better.log,
     presentmon.csv và/hoặc probe.out):
       python analyze_v17r130_run.py <thu_muc_luot_do>

  2. So sánh nhiều lượt đo (ví dụ thư mục captures\ chứa 580_flip_off, 580_flip_on,
     130_flip_off, 130_flip_on):
       python analyze_v17r130_run.py --compare <thu_muc_cha>
"""

import argparse
import csv
import glob
import math
import os
import re
import statistics
import sys


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    idx = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def parse_presentmon_csv(csv_path):
    if not csv_path or not os.path.isfile(csv_path):
        return None
    frame_ms = []
    pcl_ms = []
    gpu_ms = []
    display_ms_col = None
    pcl_col = None
    gpu_col = None

    with open(csv_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return None
        cols = {c.strip(): c for c in reader.fieldnames}
        # PresentMon v2 / v1 column detection
        for cand in ["msBetweenDisplayChange", "MsBetweenDisplayChange", "msBetweenPresents", "MsBetweenPresents"]:
            if cand in cols:
                display_ms_col = cols[cand]
                break
        for cand in [
            "msClickToPhotonLatency",
            "ClickToPhotonLatency",
            "AllInputToPhotonLatency",
            "msAllInputToPhotonLatency",
            "msUntilDisplayed",
            "MsUntilDisplayed",
        ]:
            if cand in cols:
                pcl_col = cols[cand]
                break
        for cand in ["msGPUActive", "GPUActive", "msGPUTime", "GPUDuration"]:
            if cand in cols:
                gpu_col = cols[cand]
                break

        for row in reader:
            if display_ms_col:
                try:
                    v = float(row[display_ms_col])
                    if 0.1 < v < 2000.0:
                        frame_ms.append(v)
                except (ValueError, TypeError):
                    pass
            if pcl_col:
                try:
                    v = float(row[pcl_col])
                    if 0.0 < v < 2000.0:
                        pcl_ms.append(v)
                except (ValueError, TypeError):
                    pass
            if gpu_col:
                try:
                    v = float(row[gpu_col])
                    if 0.0 < v < 2000.0:
                        gpu_ms.append(v)
                except (ValueError, TypeError):
                    pass

    if not frame_ms:
        return None

    frame_sorted = sorted(frame_ms)
    avg_ms = sum(frame_ms) / len(frame_ms)
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    p99_ms = percentile(frame_sorted, 99.0)
    p999_ms = percentile(frame_sorted, 99.9)
    low1_fps = 1000.0 / p99_ms if p99_ms else 0.0
    low01_fps = 1000.0 / p999_ms if p999_ms else 0.0

    pcl_sorted = sorted(pcl_ms)
    return {
        "samples": len(frame_ms),
        "frame_col": display_ms_col,
        "pcl_col": pcl_col or "N/A",
        "gpu_col": gpu_col or "N/A",
        "avg_fps": round(avg_fps, 2),
        "low1_fps": round(low1_fps, 2),
        "low01_fps": round(low01_fps, 2),
        "avg_frametime_ms": round(avg_ms, 3),
        "pcl_avg_ms": round(sum(pcl_ms) / len(pcl_ms), 2) if pcl_ms else None,
        "pcl_p95_ms": round(percentile(pcl_sorted, 95.0), 2) if pcl_sorted else None,
        "gpu_avg_ms": round(sum(gpu_ms) / len(gpu_ms), 3) if gpu_ms else None,
    }


def parse_probe(probe_path):
    if not probe_path or not os.path.isfile(probe_path):
        return None
    txt = open(probe_path, "r", encoding="utf-8", errors="replace").read()
    calls = re.findall(r"call=(\d+)\s+NGX=(0x[0-9a-fA-F]+)\s+current=(\d+)\s+legacy=(\d+)\s+ms=([0-9.]+)", txt)
    unexpected_load = "Unexpected live XeFG module" in txt
    passed = (
        len(calls) == 3
        and all(c[1].lower() == "0x00000001" and c[2] == "1" and c[3] == "1" for c in calls)
        and not unexpected_load
    )
    return {
        "pass": passed,
        "calls": len(calls),
        "unexpected_load": unexpected_load,
        "first_call_ms": float(calls[0][4]) if calls else None,
    }


def parse_optiscaler_log(log_path):
    if not log_path or not os.path.isfile(log_path):
        return None
    flip_disabled = 0
    flip_mentions = 0
    supp_fi_ok = 0
    supp_dlssg_ok = 0
    interp_fi_ok = 0
    interp_fi_fail = 0
    interp_dlssg_ok = 0
    interp_dlssg_fail = 0
    errors = 0

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "] [E] " in line:
                errors += 1
            if "FlipMetering is disabled!" in line:
                flip_disabled += 1
            elif "flipmeter" in line.lower():
                flip_mentions += 1
            if "FrameInterpolation.SupportsInterpolationTime" in line and "FAIL" not in line:
                supp_fi_ok += 1
            if "DLSSG.SupportsInterpolationTime" in line and "FAIL" not in line:
                supp_dlssg_ok += 1
            if "'FrameInterpolation.InterpolationTime'" in line:
                if "FAIL" in line:
                    interp_fi_fail += 1
                else:
                    interp_fi_ok += 1
            if "'DLSSG.InterpolationTime'" in line:
                if "FAIL" in line:
                    interp_dlssg_fail += 1
                else:
                    interp_dlssg_ok += 1

    return {
        "flip_disabled": flip_disabled,
        "flip_mentions": flip_mentions,
        "supp_fi_ok": supp_fi_ok,
        "supp_dlssg_ok": supp_dlssg_ok,
        "interp_fi_ok": interp_fi_ok,
        "interp_fi_fail": interp_fi_fail,
        "interp_dlssg_ok": interp_dlssg_ok,
        "interp_dlssg_fail": interp_dlssg_fail,
        "errors": errors,
    }


def parse_xefg_log(log_path):
    if not log_path or not os.path.isfile(log_path):
        return None
    txt = open(log_path, "r", encoding="utf-8", errors="replace").read()
    lines = txt.splitlines()

    build_m = re.search(r'programs_build.*"id":"([^"]+)"', txt)
    ver_m = re.search(r"XeFG version ([0-9.]+)", txt)
    time_site_m = re.search(r"time\s+([0-9A-Fa-f]+)", txt)
    host_m = re.search(r'xefg_host\s+(.*)', txt)
    wmma_m = re.findall(r'wmma_route\s+(.*)', txt)
    custom_interp_hits = sum(1 for l in lines if "custom_interp_time" in l)
    vk_fallback_hits = sum(1 for l in lines if "vk_bridge_fallback" in l)

    evals = re.findall(
        r"eval_summary.*evals=(\d+)\s+real=(\d+)\s+ok=(\d+).*warn=(\d+).*fail=(\d+)",
        txt,
    )
    last_eval = evals[-1] if evals else None

    stamps = re.findall(
        r"completion_stamp.*completed=(\d+)\s+incomplete=(\d+)\s+late=(\d+)\s+pending=(\d+)",
        txt,
    )
    total_incomplete = sum(int(s[1]) for s in stamps)
    total_late = sum(int(s[2]) for s in stamps)

    cad_fps = []
    cad_base_ms = []
    cad_wait_ms = []
    total_reanchors = 0
    for m in re.finditer(
        r'cadence.*"base_ms":([0-9.]+),"fps":([0-9.]+),"output_fps":([0-9.]+),"wait_avg_ms":([0-9.]+),"reanchors":(\d+)',
        txt,
    ):
        cad_base_ms.append(float(m.group(1)))
        cad_fps.append(float(m.group(3)))
        cad_wait_ms.append(float(m.group(4)))
        total_reanchors += int(m.group(5))

    return {
        "build_id": build_m.group(1) if build_m else "unknown",
        "xefg_ver": ver_m.group(1) if ver_m else "unknown",
        "time_site_rva": time_site_m.group(1) if time_site_m else "none",
        "xefg_host": host_m.group(1).strip() if host_m else "not_found",
        "wmma_route_last": wmma_m[-1].strip() if wmma_m else "not_found",
        "custom_interp_hits": custom_interp_hits,
        "vk_fallback_hits": vk_fallback_hits,
        "evals": int(last_eval[0]) if last_eval else 0,
        "eval_ok": int(last_eval[2]) if last_eval else 0,
        "eval_warn": int(last_eval[3]) if last_eval else 0,
        "eval_fail": int(last_eval[4]) if last_eval else 0,
        "incomplete": total_incomplete,
        "late": total_late,
        "cadence_windows": len(cad_fps),
        "cadence_median_out_fps": round(statistics.median(cad_fps), 1) if cad_fps else None,
        "cadence_median_base_ms": round(statistics.median(cad_base_ms), 2) if cad_base_ms else None,
        "cadence_median_wait_ms": round(statistics.median(cad_wait_ms), 3) if cad_wait_ms else None,
        "reanchors": total_reanchors,
    }


def find_first(folder, patterns):
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(folder, pat)))
        if matches:
            return matches[-1]
    return None


def inspect_run(folder):
    name = os.path.basename(os.path.abspath(folder))
    probe = parse_probe(find_first(folder, ["probe.out", "*probe*.out"]))
    pm = parse_presentmon_csv(find_first(folder, ["presentmon*.csv", "*.csv"]))
    opt = parse_optiscaler_log(find_first(folder, ["OptiScaler*.log"]))
    xefg = parse_xefg_log(find_first(folder, ["dlssg_to_xefg*.log"]))
    return {"name": name, "probe": probe, "pm": pm, "opt": opt, "xefg": xefg}


def print_single_report(res):
    print(f"=== BAO CAO LUOT DO: {res['name']} ===")
    if res["probe"]:
        p = res["probe"]
        st = "PASS" if p["pass"] else "FAIL"
        print(f"[Gate 1 - Pre-Init Probe]   {st} (calls={p['calls']}, first_ms={p['first_call_ms']}, early_load={p['unexpected_load']})")
    else:
        print("[Gate 1 - Pre-Init Probe]   (khong co probe.out trong thu muc)")

    if res["opt"]:
        o = res["opt"]
        flip_ok = o["flip_disabled"] == 0
        print(f"[Gate 2 - FlipMetering]     {'OK (khong thay dong disabled)' if flip_ok else 'CANH BAO: FlipMetering is disabled!'}")
        print(f"   OptiScaler [E]={o['errors']} | FI.Interp OK/FAIL={o['interp_fi_ok']}/{o['interp_fi_fail']} | DLSSG.Interp OK/FAIL={o['interp_dlssg_ok']}/{o['interp_dlssg_fail']}")
    else:
        print("[Gate 2 - FlipMetering]     (khong co OptiScaler*.log)")

    if res["xefg"]:
        x = res["xefg"]
        health = "PASS" if (x["eval_fail"] == 0 and x["incomplete"] == 0 and x["late"] == 0) else "CHECK"
        print(f"[Gate 3 - XeFG & WMMA]      {health} | build={x['build_id']} | time_rva={x['time_site_rva']} | custom_interp_time={x['custom_interp_hits']} | vk_fallback={x['vk_fallback_hits']}")
        print(f"   wmma_route : {x['wmma_route_last']}")
        print(f"   xefg_host  : {x['xefg_host']}")
        print(f"   evals={x['evals']} ok={x['eval_ok']} fail={x['eval_fail']} warn={x['eval_warn']} | incomplete={x['incomplete']} late={x['late']} | reanchors={x['reanchors']}")
        if x["cadence_windows"] > 0:
            print(f"   cadence ({x['cadence_windows']} windows): median out_fps={x['cadence_median_out_fps']} | base_ms={x['cadence_median_base_ms']} | wait_ms={x['cadence_median_wait_ms']}")
    else:
        print("[Gate 3 - XeFG & WMMA]      (khong co dlssg_to_xefg*.log)")

    if res["pm"]:
        m = res["pm"]
        print(f"[Gate 4 - PresentMon]       samples={m['samples']} ({m['frame_col']})")
        print(f"   Avg FPS={m['avg_fps']} | 1% Low={m['low1_fps']} | 0.1% Low={m['low01_fps']} | Avg GPU={m['gpu_avg_ms']} ms")
        print(f"   PCL ({m['pcl_col']}): Avg={m['pcl_avg_ms']} ms | P95={m['pcl_p95_ms']} ms")
    else:
        print("[Gate 4 - PresentMon]       (khong co presentmon.csv)")


def compare_runs(parent_dir):
    subdirs = [
        os.path.join(parent_dir, d)
        for d in sorted(os.listdir(parent_dir))
        if os.path.isdir(os.path.join(parent_dir, d))
    ]
    if not subdirs:
        print("Khong tim thay thu muc con trong:", parent_dir)
        sys.exit(1)

    rows = []
    print("| Run | Avg FPS | 1% Low | PCL Avg (ms) | PCL P95 (ms) | GPU (ms) | FlipDisabled | custom_interp | EvalFail | Late | Reanchors |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sd in subdirs:
        r = inspect_run(sd)
        pm = r["pm"] or {}
        opt = r["opt"] or {}
        x = r["xefg"] or {}
        row = {
            "run": r["name"],
            "avg_fps": pm.get("avg_fps", ""),
            "low1_fps": pm.get("low1_fps", ""),
            "pcl_avg_ms": pm.get("pcl_avg_ms", ""),
            "pcl_p95_ms": pm.get("pcl_p95_ms", ""),
            "gpu_avg_ms": pm.get("gpu_avg_ms", ""),
            "flip_disabled": opt.get("flip_disabled", ""),
            "custom_interp_hits": x.get("custom_interp_hits", ""),
            "eval_fail": x.get("eval_fail", ""),
            "late": x.get("late", ""),
            "reanchors": x.get("reanchors", ""),
        }
        rows.append(row)
        print(
            f"| {row['run']} | {row['avg_fps']} | {row['low1_fps']} | {row['pcl_avg_ms']} | {row['pcl_p95_ms']} | "
            f"{row['gpu_avg_ms']} | {row['flip_disabled']} | {row['custom_interp_hits']} | {row['eval_fail']} | {row['late']} | {row['reanchors']} |"
        )

    out_csv = os.path.join(parent_dir, "comparison_summary.csv")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nDa xuat bang tong hop:", out_csv)


def main():
    ap = argparse.ArgumentParser(description="Phan tich so do Windows/GPU cho v17r130 Preview Sync")
    ap.add_argument("target", help="Thu muc 1 luot do, hoac thu muc cha khi dung --compare")
    ap.add_argument("--compare", action="store_true", help="So sanh tat ca thu muc con va xuat comparison_summary.csv")
    args = ap.parse_args()
    if args.compare:
        compare_runs(args.target)
    else:
        print_single_report(inspect_run(args.target))


if __name__ == "__main__":
    main()
