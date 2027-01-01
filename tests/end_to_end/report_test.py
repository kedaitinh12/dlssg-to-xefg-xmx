#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The menu's "Make a report to send", on Windows: a folder as a player has it, with OptiScaler's files made up, is given to recording.exe, which plays some frames
by the mod and presses the button. The zip has to have everything that there is, and the names of the player and of the computer nowhere, also not in the dumps.
One of these is of a real process that had a dll loaded out of the player's folder, and it has to be readable as before.

  report_test.py <the folder with recording.exe, the mod, libxess_fg.dll, d3d10warp.dll and a folder "recording">"""
import ctypes
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

PLAYER, COMPUTER = "Tester Nguy\u1ec5n", "TESTERS-PC"
MOD = "dlssg_to_xefg_intel_is_better"


def folder(e2e: Path) -> tuple[Path, Path]:
    """A game's folder with OptiScaler in it, and the mod where the package has it."""
    game = e2e / "report" / "Users" / PLAYER / "Game"
    mod = game / "custom" / "XeMFG XMX" / "dlssg"
    shutil.rmtree(e2e / "report", ignore_errors=True)
    mod.mkdir(parents=True)
    (game / "plugins").mkdir()
    shutil.copy2(e2e / f"{MOD}.dll", mod)
    shutil.copytree(e2e / "xefg_mfg_programs", mod / "xefg_mfg_programs")
    for name in ("recording.exe", "d3d10warp.dll", "libxess_fg.dll"):
        shutil.copy2(e2e / name, game)
    return game, mod


def fill(game: Path, mod: Path) -> None:
    (game / "plugins" / "dlssg_to_xefg_loader.asi").write_bytes(b"a loader")
    (game / "OptiScaler.ini").write_text(f"[Log]\nLogToFile=true\nLogFileName=auto\nSingleFile=auto\n\n[Plugin.XeMFG XMX]\nSome=C:\\Users\\{PLAYER}\\x\n", encoding="utf-8")
    with open(game / "OptiScaler.log", "w", encoding="utf-8", newline="\n") as log:
        log.write("OptiScaler's first line\n")
        for i in range(70000):
            log.write(f"[12:00:00.{i:06}] [T] LoadLibraryExW: C:\\Users\\{PLAYER}\\Game\\some{i}.dll for {COMPUTER.lower()}, by {PLAYER}\n")
        log.write("OptiScaler's last line\n")
    (mod / f"{MOD}.log").write_text("the start before\n" + f"C:\\\\Users\\\\{PLAYER}\\\\Game\n" * 2000, encoding="utf-8")  # long enough to be kept as .previous.log
    (mod / "dlssg_to_xefg_measure_result.txt").write_text("measured\n", encoding="utf-8")
    (mod / "dlssg_to_xefg_crash_1.dmp").write_bytes(b"cut off")
    (game / "OptiScaler_crash_C0000005_20270101_120000.dmp").write_bytes(b"MDMP" + bytes(5000) + PLAYER.encode("utf-16-le"))


def dump(game: Path, to: Path) -> None:
    """This process's, as the mod would write it, with a dll of the player's loaded. What lies behind the end of it is no matter to those who read it."""
    library = game / "libxess_fg.dll"
    kernel, helper = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("dbghelp", use_last_error=True)
    kernel.LoadLibraryExW.restype = kernel.CreateFileW.restype = kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.LoadLibraryExW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32]
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    helper.MiniDumpWriteDump.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    assert kernel.LoadLibraryExW(str(library.resolve()), None, 1), "the dll can't be loaded"  # without its dependencies, and without a start
    file = kernel.CreateFileW(str(to), 0x40000000, 0, None, 2, 0, None)
    assert helper.MiniDumpWriteDump(kernel.GetCurrentProcess(), os.getpid(), file, 0x20 | 0x1000, None, None, None), ctypes.get_last_error()
    kernel.CloseHandle(file)
    with open(to, "ab") as more:
        more.write(b"\1" + PLAYER.encode("utf-16-le") + b"\0\0" + PLAYER.encode("utf-8") + b"\0" + COMPUTER.lower().encode("utf-16-le") + b"\0\0" + f"c:/users/{PLAYER}/x".encode("utf-8"))


def modules(data: bytes) -> list[str]:
    """The names of a minidump's modules, by its list of streams (MINIDUMP_HEADER, ModuleListStream)."""
    assert data[:4] == b"MDMP"
    count, at = struct.unpack_from("<II", data, 8)
    for i in range(count):
        kind, _, where = struct.unpack_from("<III", data, at + 12 * i)
        if kind == 4:
            names = []
            for m in range(struct.unpack_from("<I", data, where)[0]):
                name = struct.unpack_from("<I", data, where + 4 + 108 * m + 20)[0]
                size = struct.unpack_from("<I", data, name)[0]
                names.append(data[name + 4:name + 4 + size].decode("utf-16-le"))
            return names
    raise AssertionError("no modules in the dump")


def names_in(data: bytes) -> list[str]:
    """Who can be found in it. Large and small letters are one."""
    found = []
    for name in (PLAYER, PLAYER.split()[1], COMPUTER):
        for form in {name, name.lower(), name.upper()}:
            for coding in ("utf-8", "utf-16-le"):
                if form.encode(coding).lower() in data.lower():
                    found.append(f"{form} ({coding})")
    return found


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    e2e = Path(sys.argv[1]).resolve()
    game, mod = folder(e2e)
    fill(game, mod)
    dump(game, mod / "dlssg_to_xefg_hang_2.dmp")
    was = (mod / "dlssg_to_xefg_hang_2.dmp").read_bytes()
    assert names_in(was), "the dump has no name in it that could be taken out"

    where = e2e / "report.txt"
    where.unlink(missing_ok=True)
    env = dict(os.environ, USERNAME=PLAYER, COMPUTERNAME=COMPUTER, USERDOMAIN=COMPUTER, USERPROFILE=f"C:\\Users\\{PLAYER}", XEFG_LOG_STYLE=f"C:\\Users\\{PLAYER}\\y")
    # By paths from the game's folder: recording.exe takes them in the code page of this Windows, which doesn't have every letter of a name
    up = os.path.relpath(e2e, game)
    subprocess.run([str(game / "recording.exe"), str((mod / f"{MOD}.dll").relative_to(game)), f"{up}\\recording", "-rounds", "1", "-report", f"{up}\\report.txt"],
                   cwd=game, env=env, check=True, timeout=300)
    file = Path(where.read_text(encoding="utf-8"))
    assert file.parent == mod and file.name.startswith("XeMFG-Report-") and not list(mod.glob("*.part")), file

    with zipfile.ZipFile(file) as made:
        assert made.testzip() is None
        parts = {name: made.read(name) for name in made.namelist()}
    for name, data in parts.items():
        print(f"{len(data):>10}  {name}")
    for name, data in parts.items():
        found = names_in(data) + names_in(name.encode("utf-8"))
        assert not found, f"{name} has a name in it: {', '.join(found)}"
    assert set(parts) == {"report.txt", "files.txt", f"mod/{MOD}.log", f"mod/{MOD}.previous.log", "mod/dlssg_to_xefg_measure_result.txt", "mod/xefg_mfg_programs/build_id.txt",
                          "OptiScaler/OptiScaler.ini", "OptiScaler/OptiScaler.log", "dumps/dlssg_to_xefg_hang_2.dmp"}, sorted(parts)

    report = parts["report.txt"].decode("utf-8")
    print(report)
    for wanted in ("Program           recording.exe", f"The mod           {MOD}.dll, build ", "Generating 2x", "XeFG 1.", "XEFG_LOG_STYLE=C:\\Users\\player\\y", "\nGraphics card ",
                   "OptiScaler/OptiScaler.log, ", ": its beginning and its end", "OptiScaler_crash_C0000005_20270101_120000.dmp, ", "dlssg_to_xefg_crash_1.dmp, 7 bytes", ": it isn't whole",
                   "something else of the"):
        assert wanted in report, f"report.txt doesn't say \"{wanted}\""
    assert f"{MOD}.log, 0 bytes" not in report, "the log is open, and its folder doesn't know its size yet"
    log = parts["OptiScaler/OptiScaler.log"].decode("utf-8")
    assert log.startswith("OptiScaler's first line\n") and log.endswith("OptiScaler's last line\n") and "bytes were here]" in log and "by player\n" in log and len(log) < 7 << 20
    assert parts[f"mod/{MOD}.previous.log"].startswith(b"the start before") and b"report: the menu's button was pressed" in parts[f"mod/{MOD}.log"]

    files = parts["files.txt"].decode("utf-8")
    for one in (mod / f"{MOD}.dll", game / "libxess_fg.dll", game / "recording.exe", game / "plugins" / "dlssg_to_xefg_loader.asi", mod / "xefg_mfg_programs" / "build_id.txt"):
        line = next((line for line in files.splitlines() if line.startswith(hashlib.sha256(one.read_bytes()).hexdigest()) and line.endswith("\\" + one.name)), None)
        assert line, f"files.txt has no right checksum of {one.name}"
        print(line)
    assert "<game>\\recording.exe" in files and "d3d12.dll" in files.lower()

    # Nothing has moved in the dump, and nothing but the names is another: who reads it finds the same modules
    cleaned = parts["dumps/dlssg_to_xefg_hang_2.dmp"]
    before, after = modules(was), modules(cleaned)
    assert len(was) == len(cleaned) and len(before) == len(after) > 5
    assert [Path(name).name for name in before] == [Path(name).name for name in after]
    ours = next(name for name in after if name.endswith("libxess_fg.dll"))
    assert f"\\Users\\{'x' * len(PLAYER)}\\Game\\" in ours, ours
    print(f"{len(after)} modules in the dump, one of them {ours}\nOK")


if __name__ == "__main__":
    main()
