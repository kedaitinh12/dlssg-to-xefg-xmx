#!/usr/bin/env python3
"""Setup.bat of the packages (tools/package) as a player starts it, with Windows' own PowerShell, on made-up games: nothing of NVIDIA's, Intel's or OptiScaler's is in them.

What it puts where, what it writes in OptiScaler.ini and what it leaves alone, what "check" says, and that "undo" leaves the game as it was, byte by byte."""
from pathlib import Path
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MOD = 'custom/XeMFG XMX/dlssg/dlssg_to_xefg_intel_is_better.dll'
LOADER = 'plugins/dlssg_to_xefg_loader.asi'
NEW = b'MZ OptiScaler OptiPluginInit FGNvngxReplacement NvngxFG FlipMeter'
OLD = b'MZ OptiScaler 0.7'
INI = ('; Gi\u1eef nguy\u00ean d\u00f2ng n\u00e0y\r\n[FrameGen]\r\nEnabled=auto\r\n; the input\r\nFGInput=auto\r\nFGOutput=auto\r\n\r\nFGNvngxReplacement=auto\r\n[Libraries]\r\n'
       'OptiDllPath=auto\r\n\r\n[Plugins]\r\nPath=auto\r\nLoadAsiPlugins=auto\r\n\r\n[fakenvapi]\r\nLowLatencyOutput = auto\r\n\r\n[XeMFG XMX]\r\nModel=16').encode()


def put(path: Path, data: bytes = b'x') -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def exe(bits: int, more: bytes = b'') -> bytes:
    return b'MZ'.ljust(0x3C, b'\0') + struct.pack('<I', 0x40) + b'PE\0\0' + struct.pack('<H', 0x8664 if bits == 64 else 0x14C) + b'\0' * 64 + more


def files(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob('*') if p.is_file()}


def package(folder: Path, edition: str) -> dict:
    """As make_packages.sh makes it, with a word in place of every file"""
    names = [MOD, 'custom/XeMFG XMX/dlssg/xefg_mfg_programs/build_id.txt', 'custom/XeMFG XMX/dlssg/LICENSE', 'XeMFG-Guide/00-START-HERE.txt']
    names += [LOADER] if edition == 'OptiScaler' else ['XeMFG-Standalone64.asi', 'XeMFG-Standalone32.asi', 'XeMFG-Host.exe', 'XeMFG-Standalone.ini', 'XeMFG-SR/libxess.dll']
    for name in names:
        put(folder / name, name.encode())
    for name in 'Setup.bat', 'Get-files.bat':
        text = (ROOT / 'tools/package' / name).read_bytes().replace(b'\r\n', b'\n').replace(b'@EDITION@', edition.encode()).replace(b'\n', b'\r\n')
        put(folder / name, text)
    made = {name: (folder / name).read_bytes() for name in names + ['Setup.bat', 'Get-files.bat']}  # and not what the folder has beside them
    lists = put(folder / 'XeMFG-Guide/files.txt', ''.join(f'{len(data)}\t{name}\r\n'.replace('/', '\\') for name, data in made.items()).encode())
    return made | {'XeMFG-Guide/files.txt': lists.read_bytes()}


def start(bat: Path, *what: str, code: int = 0, says: str = '') -> str:
    line = ' '.join([f'"{bat}"'] + [f'"{w}"' if ' ' in w else w for w in what])
    done = subprocess.run(f'cmd /d /s /c "{line}"', capture_output=True, stdin=subprocess.DEVNULL, cwd=bat.anchor, timeout=300)
    text = (done.stdout + done.stderr).decode('utf-8', 'replace')
    print(f'=== {bat.parent.name}: {" ".join(what)} -> {done.returncode}\n{text}', flush=True)
    assert done.returncode == code, f'{what}: exit code {done.returncode}, not {code}'
    assert says in text.replace('\r\n', ''), f'{what}: it does not say "{says}"'
    return text


def keys(game: Path) -> dict:
    found, section = {}, ''
    for line in (game / 'OptiScaler.ini').read_text('utf-8').splitlines():
        if line.startswith('['):
            section = line.strip('[]')
        elif '=' in line and not line.startswith(';'):
            key, value = line.split('=', 1)
            found[f'{section}.{key.strip()}'] = value.strip()
    return found


def expect(game: Path, **wanted: str) -> None:
    is_ = keys(game)
    for key, value in wanted.items():
        key = key.replace('__', '.')
        assert is_.get(key) == value, f'{key} is {is_.get(key)}, not {value}'


def new_layout(work: Path) -> None:
    # The newer layout: OptiScaler's own folder is beside its dll. The package is unpacked beside OptiScaler.ini, and the game has no frame generation
    game = work / "a game's [folder], with & in it"
    put(game / 'game.exe', exe(64))
    put(game / 'dxgi.dll', NEW)
    put(game / 'OptiScaler.ini', INI)
    put(game / 'OptiScaler/streamline/sl.interposer.dll')
    put(game / 'OptiScaler/streamline/nvngx_dlssg.dll')  # OptiScaler's, so the game still has none of its own
    before = files(game)
    made = package(game, 'OptiScaler')
    put(game / 'libxess_fg.dll')  # by Get-files.bat, before
    put(game / 'Get-files.list.txt', b'libxess_fg.dll\r\n')
    start(game / 'Setup.bat', 'check', code=1, says='start Setup.bat there and choose install')
    assert (game / 'OptiScaler.ini').read_bytes() == INI, 'check changed something'
    start(game / 'Setup.bat', 'install', says='NVIDIA Streamline')
    now = files(game)
    for name, data in made.items():
        assert now.get(f'OptiScaler/{name}') == data, f'{name} is not in the folder OptiScaler'
        assert name == 'Setup.bat' or name not in now, f'{name} is there twice'
    assert 'OptiScaler/libxess_fg.dll' in now and not (game / 'custom').exists() and not (game / 'plugins').exists()
    expect(game, Plugins__LoadAsiPlugins='true', FrameGen__FGNvngxReplacement='XeMFG XMX', FrameGen__FGInput='upscaler', FrameGen__FGOutput='dlssg', FrameGen__Enabled='true')
    assert now['OptiScaler.ini.before-XeMFG'] == INI
    written = now['OptiScaler.ini'].split(b'\n')
    assert len(written) == len(INI.split(b'\n')) and written[0] == INI.split(b'\n')[0] and all(line.endswith(b'\r') for line in written[:-1]), 'more of the ini changed than it should'
    start(game / 'Setup.bat', 'check', code=1, says='sl.common.dll')
    for name in 'sl.common.dll', 'sl.dlss_g.dll':
        before[f'OptiScaler/streamline/{name}'] = put(game / 'OptiScaler/streamline' / name).read_bytes()
    start(game / 'Setup.bat', 'check', says='Nothing is missing')
    put(game / 'OptiScaler/custom/XeMFG XMX/dlssg/amd_fidelityfx_upscaler_dx12.dll')
    start(game / 'Setup.bat', 'check', code=1, says='OptiScaler takes the first one')
    (game / 'OptiScaler/custom/XeMFG XMX/dlssg/amd_fidelityfx_upscaler_dx12.dll').unlink()
    (game / 'OptiScaler/custom/XeMFG XMX/dlssg/LICENSE').unlink()
    start(game / 'OptiScaler/Setup.bat', 'check', code=1, says='1 of the package')

    # By AMD's driver, and back again: each starts from what was there first
    start(game / 'Setup.bat', 'driver')
    expect(game, FrameGen__FGInput='dlssg', FrameGen__FGOutput='flipmeter', FrameGen__Enabled='auto', fakenvapi__LowLatencyOutput='3')
    start(game / 'Setup.bat', 'install')
    expect(game, FrameGen__FGInput='upscaler', FrameGen__FGOutput='dlssg', FrameGen__Enabled='true', fakenvapi__LowLatencyOutput='auto')

    start(game / 'Setup.bat', 'undo')
    left = files(game)
    for name in 'Setup.bat', 'OptiScaler.ini.before-XeMFG', 'OptiScaler/libxess_fg.dll', 'OptiScaler/Get-files.list.txt', 'OptiScaler/Get-files.bat':
        assert left.pop(name, None) is not None, f'{name} is gone'
    assert left.pop('OptiScaler.ini') == INI, 'the ini is not as it was'
    before.pop('OptiScaler.ini')
    assert left == before, f'undo leaves {sorted(set(left) ^ set(before))}'


def old_layout(work: Path) -> None:
    # The older layout, an Unreal game with DLSS Frame Generation of its own, the package unpacked elsewhere, and a player who has chosen something
    game = work / 'Unreal/Project/Binaries/Win64'
    put(game / 'winmm.dll', NEW)
    put(game / 'OptiScaler.ini', INI.replace(b'FGNvngxReplacement=auto', b'FGNvngxReplacement=Nukems'))
    put(work / 'Unreal/Engine/Plugins/Streamline/Binaries/Win64/sl.dlss_g.dll')
    zip_ = work / 'unpacked zip'
    made = package(zip_, 'OptiScaler')
    start(zip_ / 'Setup.bat', 'install', str(game), says='FGNvngxReplacement=XeMFG XMX in')
    expect(game, FrameGen__FGInput='nvngxfg', FrameGen__FGOutput='auto', FrameGen__FGNvngxReplacement='Nukems', FrameGen__Enabled='auto', Plugins__LoadAsiPlugins='true')
    assert files(zip_) == made and (game / MOD).exists() and (game / LOADER).exists()
    put(game / MOD.replace('.dll', '.log'), b'a log')
    (game / 'OptiScaler.ini').write_bytes((game / 'OptiScaler.ini').read_bytes().replace(b'FGInput=nvngxfg', b'FGInput=dlssg').replace(b'LoadAsiPlugins=true', b'LoadAsiPlugins=True'))
    start(zip_ / 'Setup.bat', 'undo', str(work / 'Unreal'), says='it was changed after Setup')  # the folder above will do
    expect(game, FrameGen__FGInput='dlssg', FrameGen__FGNvngxReplacement='Nukems', Plugins__LoadAsiPlugins='auto')
    assert (game / MOD.replace('.dll', '.log')).exists() and not (game / MOD).exists() and not (game / 'plugins').exists() and not (game / 'XeMFG-Setup.txt').exists()


def short_ini(work: Path) -> None:
    # An ini that has next to nothing in it, with the line ends of Linux
    zip_ = work / 'unpacked zip'
    package(zip_, 'OptiScaler')
    game = work / 'short'
    put(game / 'dxgi.dll', NEW)
    put(game / 'OptiScaler.ini', b'[FrameGen]\nEnabled=auto\n[Log]\nLogLevel=2')
    start(zip_ / 'Setup.bat', 'install', str(game))
    expect(game, Plugins__LoadAsiPlugins='true', FrameGen__FGNvngxReplacement='XeMFG XMX', FrameGen__FGInput='upscaler', FrameGen__Enabled='true', Log__LogLevel='2')
    assert b'\r' not in (game / 'OptiScaler.ini').read_bytes()
    start(zip_ / 'Setup.bat', 'undo', str(game))
    assert keys(game) == {'FrameGen.Enabled': 'auto', 'Log.LogLevel': '2'}, keys(game)


def nothing_changed(work: Path) -> None:
    # What can't work changes nothing
    zip_ = work / 'unpacked zip'
    package(zip_, 'OptiScaler')
    for name, data, why in ('none', b'MZ nobody', 'no OptiScaler'), ('old', OLD, 'too old'):
        game = work / name
        put(game / 'dxgi.dll', data)
        put(game / 'OptiScaler.ini', INI)
        before = files(game)
        start(zip_ / 'Setup.bat', 'install', str(game), code=1, says=why)
        assert files(game) == before
    start(zip_ / 'Setup.bat', 'install', code=1, says='Install OptiScaler into the game first')
    start(zip_ / 'Setup.bat', 'nonsense', code=1, says='There is no choice')


def running(work: Path) -> None:
    # The game runs: its dll can't be written
    zip_ = work / 'unpacked zip'
    package(zip_, 'OptiScaler')
    game = work / 'running'
    put(game / 'dxgi.dll', NEW)
    put(game / 'OptiScaler.ini', INI)
    put(game / MOD, b'the one before')
    import msvcrt
    with open(game / MOD, 'r+b') as held:
        msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
        start(zip_ / 'Setup.bat', 'install', str(game), code=1, says='Close the game')
        held.seek(0)
        msvcrt.locking(held.fileno(), msvcrt.LK_UNLCK, 1)
    assert (game / MOD).read_bytes() == b'the one before' and (game / 'OptiScaler.ini').read_bytes() == INI


def alone(work: Path) -> None:
    zip_ = work / 'standalone zip'
    made = package(zip_, 'Standalone')
    for bits, other in (64, 32), (32, 64):
        game = work / f'a game with {bits} bits'
        put(game / 'game.exe', exe(bits, b'the game' * 9))
        put(game / 'UnityCrashHandler64.exe', exe(96 - bits, b'bigger than the game' * 99))
        before = files(game)
        start(zip_ / 'Setup.bat', 'install', str(game), says='an ASI loader')
        now = files(game)
        assert f'XeMFG-Standalone{bits}.asi' in now and f'XeMFG-Standalone{other}.asi' not in now and MOD in now and 'XeMFG-SR/libxess.dll' in now
        before['dinput8.dll'] = put(game / 'dinput8.dll', exe(bits, '*.asi'.encode('utf-16-le'))).read_bytes()
        start(game / 'Setup.bat', 'check', says='Nothing is missing')
        put(game / 'dinput8.dll', exe(other, '*.asi'.encode('utf-16-le')))
        start(game / 'Setup.bat', 'check', code=1, says=f'an ASI loader with {bits} bits')
        before['dinput8.dll'] = (game / 'dinput8.dll').read_bytes()
        put(game / 'XeMFG-Standalone.ini', b'my settings')
        start(zip_ / 'Setup.bat', 'install', str(game))
        assert (game / 'XeMFG-Standalone.ini').read_bytes() == b'my settings'
        put(game / 'dxgi.dll', NEW)
        start(game / 'Setup.bat', 'check', code=1, says='without OptiScaler')
        (game / 'dxgi.dll').unlink()
        start(zip_ / 'Setup.bat', 'undo', str(game))
        left = files(game)
        assert left.pop('XeMFG-Standalone.ini') == b'my settings' and left == before, f'undo leaves {sorted(set(left) ^ set(before))}'
    assert files(zip_) == made
    start(zip_ / 'Setup.bat', 'driver', str(work), code=1, says='There is no choice')


def run() -> None:
    work = Path(tempfile.mkdtemp(prefix='xemfg-setup-')).resolve()
    wrong = []
    for part in new_layout, old_layout, short_ini, nothing_changed, running, alone:  # each to its end, so that one run tells of all
        try:
            part(work / part.__name__)
        except Exception as e:
            wrong.append(f'{part.__name__}: {e}')
            print(f'FAIL: {wrong[-1]}', flush=True)
    shutil.rmtree(work, ignore_errors=True)
    if wrong:
        sys.exit('FAIL: Setup.bat\n' + '\n'.join(wrong))
    print('PASS: Setup.bat')


if __name__ == '__main__':
    if os.name != 'nt':
        sys.exit('This test needs Windows.')
    run()
