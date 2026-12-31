#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Runs the cooperative-matrix kernels of src/vulkan/shaders/xefg_coopmat_layers.comp on the CPU: no driver that a test can have has 16x16x16 matrices.
The shader itself is turned into C++ and compiled with g++, a fiber for each of a group's threads, which wait for each other at the shader's barriers and
go on in a random order after each. Whatever isn't written before it is read is garbage. Kernels for the same layer have to write the same bytes:

    python3 tests/vulkan_runtime/coopmat_kernels.py          LAYER_LEAN's against the usual ones, and those against each other
    python3 tests/vulkan_runtime/coopmat_kernels.py --break  the same with a barrier less in the lean ones, which has to be seen
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import GenerateXeFgCoopMat as generator  # noqa: E402

SHIM = r"""
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <ucontext.h>
#include <vector>
using uint = uint32_t;
template <class T> struct vec4
{
	T x{}, y{}, z{}, w{};
	vec4() = default;
	template <class U> explicit vec4(U v) : x(T(v)), y(T(v)), z(T(v)), w(T(v)) {}
	template <class U> explicit vec4(const vec4<U>& v) : x(T(v.x)), y(T(v.y)), z(T(v.z)), w(T(v.w)) {}
	template <class A, class B, class C, class D> vec4(A a, B b, C c, D d) : x(T(a)), y(T(b)), z(T(c)), w(T(d)) {}
	T& operator[](size_t i) { return (&x)[i]; }
	const T& operator[](size_t i) const { return (&x)[i]; }
	vec4& operator+=(const vec4& o) { x += o.x; y += o.y; z += o.z; w += o.w; return *this; }
};
#define EACH(op) template <class T> vec4<T> operator op(const vec4<T>& a, const vec4<T>& b) { return { T(a.x op b.x), T(a.y op b.y), T(a.z op b.z), T(a.w op b.w) }; }
EACH(+) EACH(-) EACH(*) EACH(>>) EACH(&)
using uvec4 = vec4<uint>; using i16vec4 = vec4<int16_t>; using u16vec4 = vec4<uint16_t>;
struct ivec3 { int x, y, z; ivec3(int a, int b, int c) : x(a), y(b), z(c) {} };
struct uvec2 { uint x, y; uvec2(uint a, uint b) : x(a), y(b) {} };
struct uvec3 { uint x{}, y{}, z{}; uvec2 xy() const { return { x, y }; } };
using std::max; using std::min;
inline int clamp(int v, int a, int b) { return min(max(v, a), b); }
inline i16vec4 clamp(i16vec4 v, i16vec4 a, i16vec4 b) { for (int i = 0; i < 4; ++i) v[i] = min(max(v[i], a[i]), b[i]); return v; }
inline float fma(float a, float b, float c) { return std::fma(a, b, c); }
inline float uintBitsToFloat(uint v) { float f; std::memcpy(&f, &v, 4); return f; }
inline int bitfieldExtract(int v, int at, int bits) { return int(uint(v) << (32 - at - bits)) >> (32 - bits); }

// A group's threads
constexpr int kThreads = THREADS, kLanes = 32;
struct Fiber { ucontext_t context; std::vector<char> stack; bool over = false; long waits = -1; int kind = 0; };
Fiber fibers[kThreads];
ucontext_t home;
int now = 0;
long passedGroup = 0, passedLanes[kThreads / kLanes]{};
int atGroup = 0, atLanes[kThreads / kLanes]{};
struct Index { operator uint() const { return uint(now); } } gl_LocalInvocationIndex;
uvec3 gl_WorkGroupID, gl_NumWorkGroups;
constexpr struct { uint x = kThreads, y = 1, z = 1; } gl_WorkGroupSize;
void wait(int kind) // 0: the group, 1: the subgroup
{
	const int of = now / kLanes, all = kind ? kLanes : kThreads;
	int& count = kind ? atLanes[of] : atGroup;
	long& passed = kind ? passedLanes[of] : passedGroup;
	if (++count == all) { count = 0; ++passed; return; }
	Fiber& f = fibers[now];
	f.kind = kind;
	f.waits = passed;
	swapcontext(&f.context, &home);
}
void barrier() { wait(0); }
void subgroupBarrier() { wait(1); }
void subgroupMemoryBarrierShared() {}
int exchange[kThreads];
template <class T> T shuffled(T v, uint from)
{
	std::memcpy(&exchange[now], &v, 4);
	wait(1);
	T out;
	std::memcpy(&out, &exchange[now / kLanes * kLanes + int(from)], 4);
	wait(1);
	return out;
}
template <class T> T subgroupShuffleXor(T v, uint mask) { return shuffled(v, uint(now % kLanes) ^ mask); }
template <class T> T subgroupShuffle(T v, uint lane) { return shuffled(v, lane); }

// Matrices: each thread has the whole of them, and by [] the parts that are in its registers on a card
enum { gl_ScopeSubgroup, gl_MatrixUseA, gl_MatrixUseB, gl_MatrixUseAccumulator, gl_CooperativeMatrixLayoutRowMajor, gl_CooperativeMatrixLayoutColumnMajor };
template <class T, int S, uint R, uint C, int U> struct coopmat
{
	T v[R][C];
	coopmat() { std::memset(v, 0x5A, sizeof(v)); }
	explicit coopmat(int k) { for (auto& r : v) for (T& c : r) c = T(k); }
	T operator[](int i) const
	{
		const int g = (now % kLanes) >> 4, p = now & 15;
		return RADV_REG_ONLY == 2 ? v[g * 8 + i][p] : v[g + i * 2][p];
	}
};
template <class M> void coopMatLoad(M& m, const uint* words, uint at, uint stride, int layout)
{
	constexpr size_t R = std::extent_v<decltype(m.v), 0>, C = std::extent_v<decltype(m.v), 1>;
	for (size_t r = 0; r < R; ++r)
		for (size_t c = 0; c < C; ++c)
		{
			const bool rows = layout == gl_CooperativeMatrixLayoutRowMajor;
			m.v[r][c] = reinterpret_cast<const int8_t*>(words + at + (rows ? r : c) * stride)[rows ? c : r];
		}
}
template <class M> void coopMatStore(const M& m, int* to, uint at, uint stride, int)
{
	for (int i = 0; i < 8; ++i) // each lane has a sixteenth of it
		to[at + ((now % kLanes >> 4) * 8 + i) * stride + (now & 15)] = m.v[(now % kLanes >> 4) * 8 + i][now & 15];
}
template <class A, class B, class M> M coopMatMulAdd(const A& a, const B& b, M c)
{
	for (int r = 0; r < 16; ++r)
		for (int k = 0; k < 16; ++k)
			for (int o = 0; o < 16; ++o) c.v[r][o] += int(a.v[r][k]) * int(b.v[k][o]);
	return c;
}

struct Picture
{
	int w = 0, h = 0, d = 0;
	std::vector<uvec4> v;
	void Size(int a, int b, int c) { w = a; h = b; d = c; v.assign(size_t(a) * b * c, uvec4(0xCDCDCDCDu)); }
	uvec4& At(ivec3 p) { if (p.x < 0 || p.y < 0 || p.z < 0 || p.x >= w || p.y >= h || p.z >= d) { std::printf("outside: %d %d %d\n", p.x, p.y, p.z); std::exit(3); } return v[(size_t(p.z) * h + p.y) * w + p.x]; }
};
inline ivec3 textureSize(const Picture& p, int) { return { p.w, p.h, p.d }; }
inline ivec3 imageSize(const Picture& p) { return { p.w, p.h, p.d }; }
inline uvec4 texelFetch(Picture& p, ivec3 at, int) { return p.At(at); }
inline void imageStore(Picture& p, ivec3 at, uvec4 v) { p.At(at) = v; }
struct Buffer { struct Data { std::vector<uvec4> v; const uvec4& operator[](size_t i) const { return v.at(i); } } data; };
std::vector<std::pair<uint*, size_t>> groupMemory;
struct Shared { Shared(void* p, size_t words) { groupMemory.push_back({ static_cast<uint*>(p), words }); } };
"""

MAIN = r"""
std::mt19937 rng(7);
void Thread() { shader_main(); fibers[now].over = true; swapcontext(&fibers[now].context, &home); }
void Group()
{
	for (auto& [p, words] : groupMemory) for (size_t i = 0; i < words; ++i) p[i] = rng();
	for (Fiber& f : fibers)
	{
		if (f.stack.empty()) f.stack.resize(1u << 18);
		getcontext(&f.context);
		f.context.uc_stack.ss_sp = f.stack.data();
		f.context.uc_stack.ss_size = f.stack.size();
		f.context.uc_link = nullptr;
		f.over = false;
		f.waits = -1;
		makecontext(&f.context, Thread, 0);
	}
	std::array<int, kThreads> order;
	for (int i = 0; i < kThreads; ++i) order[i] = i;
	for (int left = kThreads; left > 0;)
	{
		std::shuffle(order.begin(), order.end(), rng);
		bool went = false;
		for (int i : order)
		{
			Fiber& f = fibers[i];
			if (f.over || (f.waits >= 0 && f.waits == (f.kind ? passedLanes[i / kLanes] : passedGroup))) continue;
			f.waits = -1;
			now = i;
			swapcontext(&home, &f.context);
			went = true;
			left -= f.over;
		}
		if (!went) { std::printf("the threads wait for each other\n"); std::exit(4); }
	}
}
int main(int, char** argv)
{
	const int W = 34, H = 26; // of what comes out: no multiple of a group's part
	const int py = LAYER_POOL ? 2 : 1, up = LAYER_FAMILY == 1 ? 2 : 1;
	std::mt19937 data(11);
	const auto fill = [&](Picture& p, bool positive) { for (uvec4& v : p.v) for (int i = 0; i < 4; ++i) v[i] = data() & (positive ? 0x7F7F7F7Fu : 0xFFFFFFFFu); };
	uInput.Size(W * py / up, H * py / up, LAYER_IN);
	fill(uInput, LAYER_RELU != 0);
#if LAYER_FAMILY == 1
	uSkip.Size(W, H, LAYER_IN);
	fill(uSkip, true);
	pc.words[0] = uvec4(W, H, 0, 0);
#endif
	uDst.Size(W, H, LAYER_OUT);
	for (int i = 0; i < 144 * LAYER_IN * LAYER_OUT; ++i) uWeights.data.v.push_back(uvec4(uint(data()), uint(data()), uint(data()), uint(data())));
	std::uniform_real_distribution<float> scale(0.0002f, 0.0012f), bias(-20.0f, 60.0f);
	const auto bits = [](float f) { uint v; std::memcpy(&v, &f, 4); return v; };
	for (int i = 0; i < 4 * LAYER_OUT; ++i)
	{
		uScale.data.v.push_back({ bits(scale(data)), bits(scale(data)), bits(scale(data)), bits(scale(data)) });
		uBias.data.v.push_back({ bits(bias(data)), bits(bias(data)), bits(bias(data)), bits(bias(data)) });
	}
	const int across = LAYER_POOL ? 8 : 16;
	gl_NumWorkGroups = { uint((W + across - 1) / across), uint((H + LAYER_TILE_H - 1) / LAYER_TILE_H), uint(LAYER_ZSPLIT) };
	for (gl_WorkGroupID.z = 0; gl_WorkGroupID.z < gl_NumWorkGroups.z; ++gl_WorkGroupID.z)
		for (gl_WorkGroupID.y = 0; gl_WorkGroupID.y < gl_NumWorkGroups.y; ++gl_WorkGroupID.y)
			for (gl_WorkGroupID.x = 0; gl_WorkGroupID.x < gl_NumWorkGroups.x; ++gl_WorkGroupID.x) Group();
	size_t bytes = 0, ends = 0;
	for (auto& [p, words] : groupMemory) bytes += words * 4;
	for (const uvec4& v : uDst.v) for (int i = 0; i < 16; ++i) { const int b = int8_t(v[i / 4] >> (i % 4 * 8)); ends += b == 127 || b == (LAYER_RELU ? 0 : -128); }
	std::FILE* f = std::fopen(argv[1], "wb");
	std::fwrite(uDst.v.data(), 16, uDst.v.size(), f);
	std::fclose(f);
	std::printf("%zu %.0f\n", bytes, 100.0 * double(ends) / double(uDst.v.size() * 16));
}
"""


def translate(text: str) -> str:
    text = re.sub(r"^#(version|extension)[^\n]*", "", text, flags=re.M)
    text = re.sub(r"^layout\(local_size[^\n]*", "", text, flags=re.M)
    text = re.sub(r"^layout\(constant_id = \d+\) (const uint \w+ = [^\n]*)", r"static \1", text, flags=re.M)
    text = re.sub(r"^layout\([^\n]*\) uniform (?:writeonly )?\w+2DArray (\w+);", r"static Picture \1;", text, flags=re.M)
    text = re.sub(r"^layout\([^\n]*\) readonly buffer \w+\s*\{[^\n]*\} (\w+);", r"static Buffer \1;", text, flags=re.M)
    text = re.sub(r"^layout\(push_constant\) uniform PushConstants", "static struct PushConstants", text, flags=re.M)
    text = re.sub(r"^shared (\w+)\s+(\w+)\[(.*)\];", r"static \1 \2[\3]; static Shared \2Is(\2, std::size(\2));", text, flags=re.M)
    text = re.sub(r"\binout (SUMS|coopmat<[^>]*>) ", r"\1& ", text)
    text = re.sub(r"\b(gl_WorkGroupID|gl_NumWorkGroups)\.xy\b", r"\1.xy()", text)
    return text.replace("void main()", "static void shader_main()")


def run(folder: Path, source: str, row: tuple, defines: list[str], name: str, threads: int = 128) -> tuple[bytes, int]:
    _, family, in_b, out_b, bias, pool, relu, tile_h, zsplit, acc, nt, _ = row
    cpp, exe, out = folder / f"{name}.cpp", folder / name, folder / f"{name}.bin"
    cpp.write_text(SHIM + source + MAIN)
    flags = dict(LAYER_FAMILY=family, LAYER_IN=in_b, LAYER_OUT=out_b, LAYER_BIAS=bias, LAYER_POOL=pool, LAYER_RELU=relu, LAYER_TILE_H=tile_h,
                 LAYER_ZSPLIT=zsplit, LAYER_ACC_BITS=acc, LAYER_NT=nt, THREADS=threads)
    subprocess.run(["g++", "-std=c++20", "-O2", "-w", *(f"-D{k}={v}" for k, v in flags.items()), *(f"-D{d}" for d in defines), "-o", str(exe), str(cpp)], check=True)
    said = subprocess.run([str(exe), str(out)], check=True, capture_output=True, text=True).stdout.split()
    print(f"  {name:28} {int(said[0]):6} bytes of group memory, {said[1]} % of the bytes are at an end of the range")
    return out.read_bytes(), int(said[0])


def main() -> int:
    text = generator.main and (ROOT / "src/vulkan/shaders/xefg_coopmat_layers.comp").read_text(encoding="utf-8").replace("\r\n", "\n")
    broken = "--break" in sys.argv
    if broken:
        at = text.index("addPoolSlice(warp, winBase, 0u, SUMS_OF_A);\n\t\tbarrier();\n")
        text = text[:at] + text[at:].replace("\t\tbarrier();\n", "", 1)
    source, failed, checks = translate(text), [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for row in generator.KERNELS:
            lean = row[0] in generator.LEAN
            if row[1] == 2 or (broken and not lean): # the flow kernels have nothing of what is compared here
                continue
            usual, usual_bytes = run(Path(tmp), source, row, ["RADV_REG_ONLY=2"], row[0] + "_gfx12")
            others = [(d, n, 128) for d, n in ((["RADV_REG_ONLY=0"], "_shared"), (["RADV_REG_ONLY=1"], "_gfx11")) if not broken]
            others += [(["RADV_REG_ONLY=2", "LAYER_LEAN=1"], "_lean", 128)] if lean else []
            if row[7] == 16: # groups of 256 threads, as xvk_coopmat.cpp has them for these
                others += [(["RADV_REG_ONLY=2"], "_gfx12_256", 256)] if not broken else []
                others += [(["RADV_REG_ONLY=2", "LAYER_LEAN=1"], "_lean_256", 256)] if lean else []
            for defines, suffix, threads in others:
                got, size = run(Path(tmp), source, row, defines, row[0] + suffix, threads)
                checks += 1
                same = got == usual
                if "_lean" in suffix and size > 16384:
                    failed.append(f"{row[0]}{suffix}: {size} bytes of group memory")
                if same == broken:
                    failed.append(f"{row[0]}{suffix}: {'the missing barrier was not seen' if broken else 'another picture'}")
    print("\n".join(f"FAIL: {f}" for f in failed) or f"coopmat_kernels: {checks} kernels, all as they should be")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
