# Trial, not to be merged: the shaders of a variant, in place of the ones that are here
import shutil, sys
D = 'third_party/delta_fg/'
def sub(f, *pairs):
    t = open(D + f, encoding='utf-8').read()
    for a, b in pairs:
        assert t.count(a) == 1, (f, t.count(a), a[:80])
        t = t.replace(a, b)
    open(D + f, 'w', encoding='utf-8', newline='\n').write(t)
def old(*files):
    for f in files: shutil.copy('tests/variant/old/' + f, D + f)
B, F = 'DeltaHudBare.hlsli', 'DeltaHudDrawn.hlsl'
for v in sys.argv[1].split('+'):
    if v == 'now': pass
    elif v == 'oldfind': old(F, 'DeltaHudTiles.hlsl')
    elif v == 'oldmake': old(B, 'DeltaCompositionQuads.hlsl')
    elif v == 'nolikely': sub(B, ('    return lerp(made, own, BARE_LINEAR(0.5f, 1.0f, most(max(lo - made', '    return lerp(made, own, 0.0f * BARE_LINEAR(0.5f, 1.0f, most(max(lo - made'))
    elif v == 'nostays': sub(B, ('return likely(a < 0.0f ? seen : lerp(made, still, stays)', 'return likely(a < 0.0f ? seen : lerp(made, still, 0.0f * stays)'))
    elif v == 'oldstill': sub(B, ('            float still = 1.0f;\n', '            float still = BARE_LINEAR(1.0f, 0.5f, (most(abs(hereA - hereB)) + 0.004f) / (most(abs(sceneA - sceneB)) + 0.004f));\n'),
        ('still = max(BARE_LINEAR(0.04f, 0.02f, off), BARE_LINEAR(0.75f, 0.45f, off / (most(abs(scene - hereA)) + 0.004f)));', 'still = BARE_LINEAR(0.04f, 0.02f, off);'))
    elif v == 'learnt': sub(F, ('static const uint Learnt = 2u;', 'static const uint Learnt = 6u;'), ('(hadPairs & 255u) >= Learnt;', '(hadPairs & 255u) >= 7u;'))
    elif v == 'nodoubt': sub(F, ('        if (!without && !(many', '        if (false && !without && !(many'), ('            if (without || !aside)\n', '            if (true)\n'))
    elif v == 'nosoft': sub(F, ('    [branch] if (soft != 0u)\n', '    soft = 0u;\n    [branch] if (soft != 0u)\n'))
    elif v == 'each': sub(F, ('const bool each = had != 0u;', 'const bool each = scope ? had != 0u : isDrawn(had);'))
    elif v == 'tiles': sub('DeltaHudTiles.hlsl', (' || any(had > 0.5f))', ')'))
    elif v.startswith('mine'):
        hi, lo = {'mine': ('0.45f', '0.25f'), 'mine2': ('0.3f', '0.15f'), 'mine3': ('0.7f', '0.4f')}[v]
        sub(B, ('static float unsure = 0.0f;', 'static float clearly = 1.0f; // of what XeFG counts, how much is of the warps that found none\nstatic float unsure = 0.0f;'),
            ('most(max(lo - made, made - hi)) / (most(hi - lo) + 0.06f)));', 'most(max(lo - made, made - hi)) / (most(hi - lo) + 0.06f)) * BARE_LINEAR(%s, %s, clearly));' % (hi, lo)),
            ('    const float counted = dot(share, clean);\n', '    const float counted = dot(share, clean);\n    clearly = counted;\n'))
    elif v in ('stillA', 'stillB', 'stillC'):
        by = 'BARE_LINEAR(1.0f, 0.5f, (most(abs(hereA - hereB)) + 0.004f) / (most(abs(sceneA - sceneB)) + 0.004f))'
        if v == 'stillA': sub(B, ('            float still = 1.0f;\n', '            float still = %s;\n' % by))
        if v == 'stillB': sub(B, ('still = max(BARE_LINEAR(0.04f, 0.02f, off), BARE_LINEAR(0.75f, 0.45f, off / (most(abs(scene - hereA)) + 0.004f)));', 'still = BARE_LINEAR(0.04f, 0.02f, off);'))
        if v == 'stillC': sub(B, ('            float still = 1.0f;\n            if (sure)\n', '            float still;\n'),
            ('still = max(BARE_LINEAR(0.04f, 0.02f, off), BARE', 'still = max(sure ? BARE_LINEAR(0.04f, 0.02f, off) : %s, BARE' % by))
    elif v.startswith('from'):
        hi, lo = v[4:].split(',')
        sub(B, ('BARE_LINEAR(0.75f, 0.45f, off / (', 'BARE_LINEAR(%sf, %sf, off / (' % (hi, lo)))
    else: sys.exit(v)
