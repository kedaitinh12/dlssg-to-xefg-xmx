# Trial, not for the main branch: each option on and off over the scenes of tests/end_to_end, on a software renderer, so that its default can be chosen.
import os, re, subprocess, sys, glob, time

part = sys.argv[1]
EXE, DLL = r"e2e\end_to_end.exe", r"e2e\dlssg_to_xefg_intel_is_better.dll"
out = open("results.tsv", "a", encoding="utf-8")

def S(**k):  # settings
    r = []
    for key, value in k.items(): r += ["-set", f"{key}={value}"]
    return r

PICTURE = ["-hudless", "-status", "on, by the game's picture without HUD"]
SCENES = {
    "plain": [], "long": ["-before", "30"], "fast": ["-pan", "40,10", "-before", "20"],
    "car": ["-disc", "0,0", "-pan", "40,0", "-before", "20"], "car untold": ["-disc", "0,0", "-untold", "-pan", "40,0", "-before", "20"],
    "turn": ["-turn", "0,-6"], "slow turn": ["-turn", "0,-1.5"], "lens": ["-lens", "0.03", "-pan", "16,4", "-before", "20"],
    "shadow": ["-shadow", "-pan", "40,0"], "slide": ["-before", "30", "-slide", "8,4"],
    "picture": PICTURE, "picture fast": PICTURE + ["-pan", "40,10", "-before", "20"], "picture names": PICTURE + ["-names", "-pan", "16,4", "-before", "20"],
    "picture car": PICTURE + ["-disc", "0,0", "-pan", "40,0", "-before", "20"], "picture full": PICTURE + ["-motion", "full"],
    "alpha": ["-alpha"], "alpha long": ["-alpha", "-before", "30"], "4x": ["-frames", "3"], "4x fast": ["-frames", "3", "-pan", "40,10", "-before", "20"],
    "full": ["-motion", "full"],
}
# The columns of PerfOptions.h's table (test/menu-presets), without what is the same in all
NORMAL = dict(RewrittenWarpD3D12=1, OpticalCompose=1, SkipWaits=1)
FAST = dict(NORMAL, OpticalComposeD3D12=1, ColumnSplat=1, ColumnSplatD3D12=1, HalfInputs=1, UNetScale=1, Model16UNet=1)
FINE = dict(NORMAL, OpticalComposeD3D12=1, SharpMotion=1, CleanTrails=1, MvEdgeFixMode=1, CurvedFrames=1, HudByAlpha=1, HudPanels=1)
QUADS = dict(OpticalComposeD3D12=1)
OPTIONS = {
    "own": {}, "compose": QUADS, "warp": dict(RewrittenWarpD3D12=1), "warp all": dict(RewrittenWarpD3D12=1, RewrittenWarpAll=1),
    "sharp": dict(QUADS, SharpMotion=1), "sharp shadows": dict(QUADS, SharpMotion=1, StillShadows=1), "trails": dict(QUADS, CleanTrails=1),
    "edge": dict(MvEdgeFixMode=1), "trails edge": dict(QUADS, CleanTrails=1, MvEdgeFixMode=1), "curved": dict(QUADS, CurvedFrames=1),
    "sharp trails edge": dict(QUADS, SharpMotion=1, CleanTrails=1, MvEdgeFixMode=1),
    "panels": dict(HudPanels=1), "ghost clamp": dict(GhostClamp=1), "no sharper edge": dict(SharperEdge=0), "by alpha": dict(HudByAlpha=1),
    "alpha composite": dict(HudAlphaComposite=1), "Default": NORMAL, "Max": FAST, "Quality": FINE,
    "splat": dict(QUADS, ColumnSplatD3D12=1), "fine flow": dict(FineFlow=1), "half inputs": dict(HalfInputs=1), "unet 3/4": dict(UNetScale=1), "unet 1/2": dict(UNetScale=2),
    "unet16": dict(Model16UNet=1), "unet16 3/4": dict(Model16UNet=1, UNetScale=1), "unet16 1/2": dict(Model16UNet=1, UNetScale=2),
    "Default+": dict(NORMAL, OpticalComposeD3D12=1, HudPanels=1, CurvedFrames=1), "Quality shadows": dict(FINE, StillShadows=1),
    "Quality no edge": {k: v for k, v in FINE.items() if k != "MvEdgeFixMode"}, "Quality edge 2": dict(FINE, MvEdgeFixMode=2),
    "Default+ trails": dict(NORMAL, OpticalComposeD3D12=1, HudPanels=1, CurvedFrames=1, CleanTrails=1),
    "half quality": dict(FINE, HalfInputs=1), "new Quality": {k: v for k, v in dict(FINE, StillShadows=1).items() if k not in ("HudPanels", "MvEdgeFixMode")},
    "half new Quality": {k: v for k, v in dict(FINE, StillShadows=1, HalfInputs=1).items() if k not in ("HudPanels", "MvEdgeFixMode")}, "Max splat": {k: v for k, v in FAST.items() if k != "UNetScale"},
    "u+compose": dict(UNetScale=1, OpticalComposeD3D12=1), "u+splat": dict(UNetScale=1, OpticalComposeD3D12=1, ColumnSplatD3D12=1), "u+model16": dict(UNetScale=1, Model16UNet=1),
    "u+half": dict(UNetScale=1, HalfInputs=1), "u+normal": dict(NORMAL, UNetScale=1), "Max -model16": {k: v for k, v in FAST.items() if k != "Model16UNet"},
    "Max -half": {k: v for k, v in FAST.items() if k != "HalfInputs"}, "Max -splat": {k: v for k, v in FAST.items() if k != "ColumnSplatD3D12"},
    "vk compose": dict(OpticalCompose=1), "vk waits": dict(SkipWaits=1), "vk splat": dict(OpticalCompose=1, ColumnSplat=1),
}

def clear():
    for f in glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\dlssg-to-xefg\*latch*")): os.remove(f)
    for d, _, names in os.walk("e2e"):
        for n in names:
            if re.search(r"latch|\.log$|\.session$", n):
                try: os.remove(os.path.join(d, n))
                except OSError: pass

def run(tag, scene, option, path=0, more=(), env=None):
    clear()
    settings = dict(OPTIONS[option])
    if path: settings["NetworkPath"] = path
    began = time.time()
    args = [EXE, DLL] + SCENES[scene] + S(**settings) + ["-menu"] + list(more)
    e = dict(os.environ, **(env or {}))
    try: p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=400, env=e); text, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired as t: text, code = (t.stdout or b"").decode(errors="replace") if isinstance(t.stdout, bytes) else (t.stdout or ""), -1
    def of(pattern, n=1):
        m = re.search(pattern, text)
        return m.group(n) if m else ""
    row = [tag, scene, f"path {path}", option, str(code & 0xffffffff)]
    row += [of(r"from the real picture: ([\d.]+)"), of(r"everywhere, ([\d.]+) near"), of(r"interface, ([\d.]+) around"), of(r"picture's edge: ([\d.]+)"),
            of(r"around the shadow: ([\d.]+)"), of(r"scene beside the disc: ([\d.]+)"), of(r"in turn: ([\d.]+)"), of(r"most, ([\d.]+) %"),
            of(r"against .*?: (at most.*)"), of(r"time: ([\d.]+) ms"), of(r"([\d.]+) ms for each further"), f"{time.time() - began:.0f}s"]
    print("R\t" + "\t".join(row), flush=True); out.write("\t".join(row) + "\n"); out.flush()
    if tag[0] == "y":
        print("T\t" + option + "\t" + of(r"(time: .*)"), flush=True)
        for log in glob.glob(r"e2e\*.log"):
            for l in [l for l in open(log, encoding="utf-8", errors="replace") if re.search(r"dp4a|unet|network_port|part_", l, re.I)][:60]: print("L\t" + option + "\t" + l.strip()[:220], flush=True)
    for l in dict.fromkeys(re.findall(r"  menu: (.*(?:Rewritten warp|Warp colors in comp|Size of the U-Net|Faster networks for|Half-res|splat|MV edge|Path:|XMX native).*)", text)): print("M\t" + "\t".join(row[:4]) + "\t" + l.strip()[:200], flush=True)
    with open("full.txt", "a", encoding="utf-8") as f:
        f.write(f"=== {tag} | {scene} | path {path} | {option} | exit {code}\n{text}\n")
        for log in glob.glob(r"e2e\*.log"):
            f.write("".join(l for l in open(log, encoding="utf-8", errors="replace") if re.search(r"delta_warp|clean_trails|mv_edge|sharp_motion|curved|unet_scale|half_inputs|column_splat|hud_panels|failed|error", l))[:6000])

one = [(s, o) for s in ("plain", "long", "fast", "car", "car untold", "turn", "slow turn", "lens", "shadow", "slide")
       for o in ("own", "compose", "warp", "warp all", "sharp", "sharp shadows", "trails", "edge", "trails edge", "sharp trails edge", "curved", "panels", "ghost clamp",
                 "no sharper edge", "Default", "Max", "Quality")]
two = [(s, o) for s in ("picture", "picture fast", "picture names", "picture car") for o in ("own", "sharp", "trails edge", "sharp trails edge", "curved", "alpha composite", "panels", "Default", "Max", "Quality")]
two += [(s, o) for s in ("alpha", "alpha long") for o in ("own", "by alpha", "Quality")] + [(s, o) for s in ("4x", "4x fast") for o in ("own", "sharp", "trails edge", "Default", "Max", "Quality")]
two += [(s, o) for s in ("plain", "picture") for o in ("unet16", "unet16 3/4", "unet16 1/2")] + [(s, o) for s in ("full", "picture full") for o in ("own", "half inputs")]

if part[0] == "a":   # the XMX model
    for s, o in one[int(part[1])::3]: run("a", s, o)
elif part[0] == "b":
    for s, o in two[int(part[1])::3]: run("b", s, o)
elif part[0] == "c":  # the two DP4A models
    path = int(part[1])
    for s in ("plain", "fast", "car", "picture", "picture fast", "full", "picture full"):
        for o in ("own", "splat", "fine flow", "half inputs", "unet 3/4", "unet 1/2", "Default", "Max", "Quality"):
            if (o == "half inputs") != ("full" in s) and o not in ("own", "Max"): continue
            run("c", s, o, path)
elif part[0] == "t":  # A B B A. Of a software renderer: it says how much work there is, not how long a card takes
    path = int(part[1])
    for s in ("plain", "fast"):  # which of them leave the picture as it is
        run("same", s, "own", path, ["-save", r"e2e\\own.bin"])
        for o in ("own", "compose", "warp", "warp all", "Default"): run("same", s, o, path, ["-against", r"e2e\\own.bin"])
    for o in ("compose", "warp", "sharp", "trails", "edge", "trails edge", "curved", "panels", "ghost clamp", "alpha composite", "Default", "Max", "Quality") + (("splat", "fine flow", "unet 3/4", "unet 1/2") if path else ()):
        for x in ("own", o, o, "own"): run("t " + o, "fast", x, path, ["-frames", "3", "-time", "9"])
elif part[0] == "d":  # what the first round left open
    two = [(s, o) for s in ("plain", "fast", "car", "shadow", "turn", "slow turn", "slide", "lens", "picture fast", "picture names", "4x fast", "4x")
           for o in ("own", "Default+", "Default+ trails", "Quality", "Quality shadows", "Quality no edge", "Quality edge 2")]
    for s, o in two[int(part[1])::2]: run("d", s, o)
elif part[0] == "u":  # A B B A of them, in two scenes
    for o in ("Default+", "Default+ trails", "Quality", "Quality shadows", "Quality no edge"):
        for x in ("own", o, o, "own"): run("t " + o, "turn", x, 0, ["-frames", "3", "-time", "9"])
elif part[0] == "w":  # Vulkan as on a driver where the composition may run
    any_ = ["-vulkan", "-set", "VulkanWarpAnyAmd=1"]
    for s in (("plain", "picture") if part[1] == "0" else ("turn", "car")):
        for o in ("own", "vk compose", "Default", "Default+", "Quality", "Quality shadows"): run("w", s, o, 0, any_)
elif part[0] == "h":  # depth and vectors of half the output's size, where the game's are whole
    path = int(part[1])
    for x in ([], ["-pan", "40,10", "-before", "20"], ["-disc", "0,0", "-pan", "40,0", "-before", "20"], ["-turn", "0,-6"], PICTURE, PICTURE + ["-names", "-pan", "16,4", "-before", "20"], ["-frames", "3", "-pan", "40,10"], ["-bits", "8", "-pan", "16,4"]):
        name = "full " + " ".join(a for a in x if not a.startswith("on,"))
        SCENES[name] = ["-motion", "full"] + x
        for o in ("own", "half inputs", "Quality", "half quality"): run("h", name, o, path)
    for x in ("own", "half inputs", "half inputs", "own"): run("t half inputs", "full", x, path, ["-frames", "3", "-time", "9"])
elif part[0] == "n":  # the smaller U-Net, by the kernels that it has: WARP takes them only when it is told to
    dot = {"XEFG_NETWORK_PORT_BACKEND": "dot"}
    for path, options in ((5, ("own", "unet 3/4", "unet 1/2", "Max", "Max splat")), (0, ("own", "unet16", "unet16 3/4", "unet16 1/2", "Max"))):
        for s in ("plain", "fast", "turn", "picture", "picture fast"):
            for o in options: run("n", s, o, path, env=dot)
elif part[0] == "m":  # and how much work it saves
    dot = {"XEFG_NETWORK_PORT_BACKEND": "dot"}
    for path, options in ((5, ("splat", "fine flow", "unet 3/4", "unet 1/2", "Max")), (0, ("unet16", "unet16 3/4", "warp all"))):
        for o in options:
            for x in ("own", o, o, "own"): run("t " + o, "fast", x, path, ["-frames", "3", "-time", "9"], dot)
elif part[0] == "x":  # why Max Performance isn't quicker with DP4A Performance, though what it turns on is
    dot = {"XEFG_NETWORK_PORT_BACKEND": "dot"}
    half = (("u+compose", "u+splat", "u+model16", "u+half"), ("u+normal", "Max -model16", "Max -half", "Max -splat"))[int(part[1])]
    for o in half + ("Max",):
        for x in ("own", o, o, "own"): run("t " + o, "fast", x, 5, ["-frames", "3", "-time", "9"], dot)
elif part[0] == "y":  # Max Performance took as long as nothing in one run and a fifth less in four others: from which frame on is the smaller U-Net there?
    dot = {"XEFG_NETWORK_PORT_BACKEND": "dot"}
    for n in range(2):
        for x in ("own", "Max", "unet 3/4", "Max", "own"): run(f"y{n}", "fast", x, 5, ["-frames", "3", "-time", "9"], dot)
elif part[0] == "q":  # HalfInputs again, with vectors of two thirds of the output's size as well, beside what Quality has now
    path = int(part[1])
    for size in ("thirds", "full"):
        for x in ([], ["-pan", "40,10", "-before", "20"], ["-disc", "0,0", "-pan", "40,0", "-before", "20"], ["-turn", "0,-6"], PICTURE + ["-names", "-pan", "16,4", "-before", "20"], ["-bits", "8", "-pan", "16,4"], ["-shadow", "-pan", "40,0"]):
            name = size + " " + " ".join(a for a in x if not a.startswith("on,"))
            SCENES[name] = ["-motion", size] + x
            for o in (("own", "half inputs") if size == "thirds" else ()) + ("new Quality", "half new Quality"): run("q", name, o, path)
    SCENES["thirds fast"] = ["-motion", "thirds", "-pan", "40,10", "-before", "20"]
    for x in ("new Quality", "half new Quality", "half new Quality", "new Quality"): run("t half new Quality", "thirds fast", x, path, ["-frames", "3", "-time", "9"])
elif part[0] == "v":  # Vulkan
    for s in (("plain", "picture") if part[1] == "0" else ("fast", "car")):
        for o in ("own", "vk compose", "vk waits", "vk splat", "Default", "Max", "Quality"): run("v", s, o, 0, ["-vulkan"])
