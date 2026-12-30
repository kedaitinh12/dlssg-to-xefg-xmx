import subprocess, pathlib, re, sys, os, concurrent.futures as cf
exe = next(p for p in pathlib.Path('rga').rglob('amdllpc*') if p.is_file())
env = dict(os.environ, LD_LIBRARY_PATH=f"{exe.parent}:{exe.parent.parent}")
kern = pathlib.Path('trial/kern'); tmp = pathlib.Path('out'); tmp.mkdir(exist_ok=True)
def run(*a): return subprocess.run([str(x) for x in a], capture_output=True, text=True, env=env, timeout=900)
def one(spv, gfx, noUnroll):
    s = tmp / f"{spv.stem}.{gfx}.{int(noUnroll)}.s"
    r = run(exe, f'--gfxip={gfx}', '--filetype=asm', '-o', s, f'trial/pipes/{spv.stem}.{int(noUnroll)}.pipe')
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
jobs = [(f, g, u) for f in files for g in (('10.3.0', '11.0.0', '12.0.1') if not f.name.startswith('coop') else ('12.0.1',)) for u in (False, True)]
print(one(*jobs[0]))
if '--first' in sys.argv: sys.exit()
with cf.ThreadPoolExecutor(os.cpu_count()) as ex: res = list(ex.map(lambda j: one(*j), jobs))
for (f, g, u), (d, err) in zip(jobs, res):
    print(f"{f.stem:44} {g:7} {'profile' if u else 'usual  '} " + ' '.join(f'{k}={v}' for k, v in d.items()) if d else f'FAILED {f.name} {g} {u} ' + err[-200:].replace('\n', ' '))
