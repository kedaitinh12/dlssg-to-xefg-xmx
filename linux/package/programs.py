#!/usr/bin/env python3
"""programs.py FOLDER [CACHE]: the shaders of XeFG's model 16 that Intel only has for its XMX, ported to DP4a by MFG-Unlocker (MIT, Copyright (c) 2026
Michael Robles). They are taken out of its release dll, of which nothing else is used and none of whose code runs. tools/GenerateXeFgPrograms.ps1 is the
same for Windows."""
import hashlib, io, pathlib, sys, tempfile, urllib.request, zipfile

URL = "https://github.com/dashdogy/MFG-Unlocker/releases/download/v1.7.0/MFGUnlocker-v1.7.0.zip"
ARCHIVE = "5bd19d03288e1ece1d0bb2030ac072b36758045028da192044dcaad73fd901dd"
DLL = "e6b6e6b70a6ed3af839c9647a32fc22660ae6b2d655062c5c072246c91fc10c7"
# What src/XeFG.cpp names in Port, by size
PROGRAMS = [
    "00b1098a80a5e662de426284e6bf7bdf82ed236eb7c8aef1e74f9ebed204019a",  # 4824
    "f4ce38ed177ab5ce31119037f60dab508938c5fa43a4332c01c5bf62f4ada042",  # 5272
    "1d07fc625b5a62002a5754374778b9d84fc751aeedcc5695926ad65c097da220",  # 5284
    "ea67bb193e1f35c2f636fec5bc597347bd2c6d16619953304b21f5627f6aaeb7",  # 5520
    "45c264e344a6894f65b29f2be5ddc81fafa831daeddeb1b4d8278426929b3d0b",  # 6848
    "402afbef69b75abd60590549fabc2836a76bf78aaf42d86d0308f6a20c1b5cb9",  # 7332
    "855ea04032a06d002e0be772a0dc941b9ba1497ad0d93e9be2c8e7f3296e2a51",  # 9204
    "2f338a641e65601e8a1b528ee001ba455db64f7e370972bcb8051657c2565e4c",  # 15788
    "51667b6d9955036a10cbd4e363881252de8ca5d3b6f210a7a3ee6cab719629a6",  # 15948
    "f4aa535a6fc74410ae8b684eb881b9fd511c6a1ac1c784cc95bd8f7fd8ea0f61",  # 15948
    "0142035fb0845ff49f5c20fe6c5ff533efc68e30b6ceedd6783da8a2a4cb95b7",  # 20372
    "13abff5d769ef56f99cb9ee7825968872e28395d77a6d344053c06cb08b8064c",  # 26164
    "f5326c8b3443b6d62911e30012de1497e5d039f8310c0164fd56d1b456d0434a",  # 49372
    "8bde7db0638cb99e399b6d250b2c0ce5174d28085e25ee8bd4b534c85f96ec9b",  # 49372
    "e6800a53087cd6cae5818f27645dbbac203c61ca016b2d4e928204e4fd9dd877",  # 49580
    "8cb7e938320fb1f189d62959e2d937eb24f9a7a1e0041d45d16b2243db6ea776",  # 49580
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(cache):
    kept = cache / "MFGUnlocker-v1.7.0.zip"
    if kept.is_file() and sha(kept.read_bytes()) == ARCHIVE:
        return kept.read_bytes()
    for attempt in range(6):
        try:
            data = urllib.request.urlopen(URL, timeout=60).read()
            break
        except OSError as error:
            print(f"programs: {error}", file=sys.stderr)
    else:
        sys.exit("programs: MFG-Unlocker's release can't be fetched")
    if sha(data) != ARCHIVE:
        sys.exit("programs: MFG-Unlocker's release isn't the one that is known")
    cache.mkdir(parents=True, exist_ok=True)
    kept.write_bytes(data)
    return data


def main():
    folder = pathlib.Path(sys.argv[1])
    cache = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(tempfile.gettempdir())
    with zipfile.ZipFile(io.BytesIO(archive(cache))) as z:
        dll = next((d for d in (z.read(n) for n in z.namelist() if n.lower().endswith(".dll")) if sha(d) == DLL), None)
    if dll is None:
        sys.exit("programs: its dll isn't the one that is known")
    wanted, at = set(PROGRAMS), dll.find(b"DXBC")
    folder.mkdir(parents=True, exist_ok=True)
    while at >= 0 and wanted:
        size = int.from_bytes(dll[at + 24:at + 28], "little")
        if 32 < size < 1 << 20 and sha(dll[at:at + size]) in wanted:
            name = sha(dll[at:at + size])
            wanted.discard(name)
            (folder / f"{name[:16]}.dxil").write_bytes(dll[at:at + size])
        at = dll.find(b"DXBC", at + 4)
    if wanted:
        sys.exit(f"programs: {len(wanted)} of {len(PROGRAMS)} aren't in it")
    # The release doesn't have its license's text, the Windows build's script has
    script = pathlib.Path(__file__).resolve().parents[2] / "tools" / "GenerateXeFgPrograms.ps1"
    text = script.read_text(encoding="utf-8").split("$LicenseText = @'", 1)[1].split("'@", 1)[0].strip()
    (folder / "LICENSE").write_text(text + "\n", encoding="utf-8")
    print(f"{len(PROGRAMS)} programs in {folder}")


main()
