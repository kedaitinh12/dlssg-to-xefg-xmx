import subprocess, pathlib, re, sys, os, concurrent.futures as cf
exe = next(p for p in pathlib.Path('rga').rglob('amdllpc*') if p.is_file())
env = dict(os.environ, LD_LIBRARY_PATH=f"{exe.parent}:{exe.parent.parent}")
kern = pathlib.Path('trial/kern'); tmp = pathlib.Path('out'); tmp.mkdir(exist_ok=True)
def run(*a): return subprocess.run([str(x) for x in a], capture_output=True, text=True, env=env, timeout=900)
# The pipeline as the tool itself writes it down, with the layout it found, and then with the wave size and a game's profile put in
def one(spv, gfx, noUnroll):
    d = tmp / f"{spv.stem}.{gfx}.{int(noUnroll)}"; d.mkdir(exist_ok=True)
    r = run(exe, f'--gfxip={gfx}', '--auto-layout-desc', '--enable-pipeline-dump', f'--pipeline-dump-dir={d}', '--filetype=asm', '-o', d / 'plain.s', spv)
    pipes = list(d.glob('*.pipe'))
    if not pipes: return None, 'no dump: ' + (r.stderr + r.stdout)[-500:] + str([p.name for p in d.iterdir()])
    t = pipes[0].read_text()
    for k, v in (('waveSize', 32), ('subgroupSize', 32), ('disableLoopUnroll', int(noUnroll))):
        t, n = re.subn(rf'options\.{k} = \w+', f'options.{k} = {v}', t)
        if not n: return None, f'{k} is not in the dump:\n' + t[:1500]
    pipes[0].write_text(t); s = d / 'k.s'
    r = run(exe, f'--gfxip={gfx}', '--filetype=asm', '-o', s, pipes[0])
    if r.returncode or not s.exists(): return None, (r.stderr + r.stdout)[-900:]
    t = s.read_text(errors='replace')
    code = [l.split()[0] for l in t.splitlines() if re.match(r'\s+[a-z]\w*_\w+', l)]
    def meta(k):
        m = re.search(rf'{k}:\s+(\S+)', t); return m[1] if m else '?'
    n = lambda pre: sum(c.startswith(pre) for c in code)
    size = re.search(r'codeLenInByte = (\d+)', t)
    return dict(ins=len(code), size=size[1] if size else '?', scratch=meta(r'\.scratch_memory_size'), v=meta(r'\.vgpr_count'), s=meta(r'\.sgpr_count'), wave=meta(r'\.wavefront_size'),
                scr=n('scratch_'), dot=n('v_dot'), mma=n('v_wmma'), br=n('s_cbranch'), rel=n('v_movrel')), ''
files = sorted(kern.glob('*.spv'))
jobs = [(f, g, u) for f in files for g in (('10.3.2', '12.0.1') if not f.name.startswith('coop') else ('12.0.1',)) for u in (False, True)]
print(one(*jobs[0]))
if '--first' in sys.argv: sys.exit()
with cf.ThreadPoolExecutor(os.cpu_count()) as ex: res = list(ex.map(lambda j: one(*j), jobs))
for (f, g, u), (d, err) in zip(jobs, res):
    print(f"{f.stem:44} {g:7} {'profile' if u else 'usual  '} " + ' '.join(f'{k}={v}' for k, v in d.items()) if d else f'FAILED {f.name} {g} {u} ' + err[-200:].replace('\n', ' '))
