# Trial, not to be merged: how long AMD's compiler takes with the ray reconstruction's own shaders, by the clock, beside an empty one
import re, statistics, subprocess, sys, time, pathlib
rga, out = sys.argv[1], pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
text = pathlib.Path("src/rr/RrShaders.h").read_text(encoding="utf-8")
src = dict(re.findall(r'constexpr char (\w+)\[\] = R"RR\((.*?)\)RR"', text, re.S))
empty = "RWTexture2D<float4> o : register(u0);\n[numthreads(8,8,1)] void main(uint2 i : SV_DispatchThreadID) { o[i] = 1; }\n"
jobs = {"empty": (empty, "main"), "PrepareCS": (src["kRrPrepareHlsl"], "PrepareCS"), "ComposeCS": (src["kRrComposeHlsl"], "ComposeCS")}
for e in ("CellsCS", "HoldCS", "EvenCS"): jobs[e] = (src["kRrEvenHlsl"], e)
for n, (s, e) in jobs.items(): (out / f"{n}.hlsl").write_text(s, encoding="utf-8")
def run(n, chip):
    s, e = jobs[n]
    a = [rga, "-s", "dx12", "--offline", "-c", chip, "--cs", str(out / f"{n}.hlsl"), "--cs-entry", e, "--cs-model", "cs_6_0", "--isa", str(out / f"{chip}_{n}.txt"), "-a", str(out / f"{chip}_{n}.csv")]
    t = time.perf_counter(); r = subprocess.run(a, capture_output=True, text=True); return time.perf_counter() - t, r
for chip in ("gfx1200", "gfx1100"):
    took = {n: [] for n in jobs}
    for k in range(6):
        for n in (jobs if k % 2 == 0 else reversed(list(jobs))):
            t, r = run(n, chip)
            if k == 0 and (n == "EvenCS" or r.returncode or "failed" in (r.stdout + r.stderr).lower()): print(chip, n, r.returncode, (r.stdout + r.stderr)[-600:])
            if k: took[n].append(t * 1000)
    base = statistics.median(took["empty"])
    for n, v in took.items(): print(f"{chip} {n}: median {statistics.median(v):.0f} ms, {statistics.median(v) - base:+.0f} beside the empty one ({min(v):.0f} to {max(v):.0f})")
for f in sorted(out.glob("*.csv")): print(f.name, f.read_text(errors="replace").replace("\n", " | ")[:420])
