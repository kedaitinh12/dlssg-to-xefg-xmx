# ptxsame.py a.ptx b.ptx: the same but for the names of the template's variables and the comments?
import re, sys
def norm(p):
    names = {}
    def name(m): return names.setdefault(m.group(0), f"N{len(names)}")
    t = open(p, encoding="utf-8", errors="replace").read()
    t = re.sub(r"//[^\n]*", "", t)
    return re.sub(r"\b_ZZ?N?\w+|\b\w*_INTERNAL_\w+", name, t).split("\n")
a, b = norm(sys.argv[1]), norm(sys.argv[2])
wrong = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
print(f"PTX {sys.argv[1]} {sys.argv[2]}: {len(a)} and {len(b)} lines, {wrong} differ")
for x, y in list((x, y) for x, y in zip(a, b) if x != y)[:6]: print("  <", x[:160]); print("  >", y[:160])
