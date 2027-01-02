// SPDX-License-Identifier: GPL-3.0-or-later
//
// A processor in plain C++ that runs what ACO made for RDNA 3 and 4: the instructions of GFX11 and GFX12 that the U-Net's kernels use, a group of four waves
// at a time, and the same layer in plain sums. The matrix multiply-add has the registers that Mesa's radv_nir_lower_cooperative_matrix.c gives it for each family.
// Any instruction or modifier that it doesn't know ends the test. So does an access outside a buffer, but for reads that the descriptor's size takes, and an output
// outside of one. It can't show what only a graphics card does: waits and hazards, what AMD's driver makes of the ELF, speed.
//
// From Valarck's experiments/aco-win-rdna2 (check_unet.cpp and check_overclockers.cpp, GPL-3.0), without what other kernels need. See NOTICE.md.
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>
using namespace std;
using U = uint32_t;
using I = int32_t;

[[noreturn]] void Fail(const string& what)
{
    fprintf(stderr, "FAIL %s\n", what.c_str());
    exit(1);
}

constexpr U Lanes = 32, Vcc = 106, M0 = 124, Null = 125, Exec = 126;
using Lane = array<U, Lanes>;

struct Buffer { uint64_t va; vector<U> data; };
struct Memory
{
    vector<Buffer> buffers;
    unsigned outside = 0; // reads past a descriptor's end, which give 0
    U* At(uint64_t va, U dwords)
    {
        for (auto& b : buffers)
            if (va >= b.va && va + dwords * 4ull <= b.va + b.data.size() * 4ull)
                return va & 3 ? nullptr : &b.data[(va - b.va) / 4];
        return nullptr;
    }
};

struct Operand { enum Kind { Scalar, Vector, Constant } kind = Constant; U value = 0, count = 1; bool sext = false, neg = false, abs = false; };
struct Op
{
    string name, text;
    vector<Operand> args;
    map<string, string> mods;
    U address = 0;
    int target = -1; // of a branch, the op's index
    function<void(struct Wave&, const Op&)> run;
};

// The instructions of GFX11 and GFX12, a descriptor's last word, the registers that a wave starts with
function<function<void(struct Wave&, const Op&)>(Op&)> More;
function<void(struct Wave&, U wave, U gx, U gy)> Start;
U LastWord = 0x31016FAC;
string Cpu = "gfx1031";

struct Wave
{
    U s[128]{};
    vector<Lane> v;
    bool scc = false, done = false, waiting = false;
    size_t pc = 0;
    Memory* memory = nullptr;
    vector<U>* lds = nullptr;
};

U Mod(const Op& op, const char* name, U otherwise = 0)
{
    const auto it = op.mods.find(name);
    return it == op.mods.end() ? otherwise : U(stoul(it->second, nullptr, 0));
}

U Read(const Wave& w, const Operand& o, U lane, U part = 0)
{
    U x = o.kind == Operand::Vector ? w.v.at(o.value + part)[lane] : o.kind == Operand::Scalar ?
        (o.value + part == Null ? 0 : w.s[o.value + part]) : part ? (I(o.value) < 0 && o.value > 0xFFFFFF00u ? ~0u : 0) : o.value;
    if (o.abs) x &= 0x7FFFFFFF;
    if (o.neg) x ^= 0x80000000;
    return x;
}

float F(U x) { return bit_cast<float>(x); }
// The mode of the objects: denormals of 32-bit floats are 0
U B(float x) { return fpclassify(x) == FP_SUBNORMAL ? bit_cast<U>(copysign(0.0f, x)) : bit_cast<U>(x); }
float Fl(U x) { return F(B(F(x))); }

U Select(U x, const string& sel, bool sext)
{
    if (sel == "DWORD") return x;
    const U n = sel.back() - '0';
    if (sel.starts_with("BYTE_")) return sext ? U(I(int8_t(x >> (8 * n)))) : x >> (8 * n) & 0xFF;
    if (sel.starts_with("WORD_")) return sext ? U(I(int16_t(x >> (16 * n)))) : x >> (16 * n) & 0xFFFF;
    Fail("selection " + sel);
}

U Dot(U a, U b)
{
    I sum = 0;
    for (U i = 0; i < 4; i++)
        sum += I(int8_t(a >> (8 * i))) * I(int8_t(b >> (8 * i)));
    return U(sum);
}

template <class T> T ToInt(U x)
{
    const float f = Fl(x);
    if (isnan(f)) return 0;
    return T(clamp(trunc(double(f)), double(numeric_limits<T>::min()), double(numeric_limits<T>::max())));
}

// A vector instruction from its inputs' values
using Fn = U (*)(U, U, U);
const map<string, pair<U, Fn>> Vector{
    { "v_mov_b32", { 1, [](U a, U, U) { return a; } } },
    { "v_add_nc_u32", { 2, [](U a, U b, U) { return a + b; } } },
    { "v_sub_nc_u32", { 2, [](U a, U b, U) { return a - b; } } },
    { "v_subrev_nc_u32", { 2, [](U a, U b, U) { return b - a; } } },
    { "v_add3_u32", { 3, [](U a, U b, U c) { return a + b + c; } } },
    { "v_add_lshl_u32", { 3, [](U a, U b, U c) { return (a + b) << (c & 31); } } },
    { "v_lshl_add_u32", { 3, [](U a, U b, U c) { return (a << (b & 31)) + c; } } },
    { "v_lshl_or_b32", { 3, [](U a, U b, U c) { return (a << (b & 31)) | c; } } },
    { "v_or3_b32", { 3, [](U a, U b, U c) { return a | b | c; } } },
    { "v_and_b32", { 2, [](U a, U b, U) { return a & b; } } },
    { "v_or_b32", { 2, [](U a, U b, U) { return a | b; } } },
    { "v_xor_b32", { 2, [](U a, U b, U) { return a ^ b; } } },
    { "v_lshlrev_b32", { 2, [](U a, U b, U) { return b << (a & 31); } } },
    { "v_lshrrev_b32", { 2, [](U a, U b, U) { return b >> (a & 31); } } },
    { "v_ashrrev_i32", { 2, [](U a, U b, U) { return U(I(b) >> (a & 31)); } } },
    { "v_bfe_u32", { 3, [](U a, U b, U c) { return c & 31 ? a >> (b & 31) & ((1u << (c & 31)) - 1) : 0; } } },
    { "v_mul_lo_u32", { 2, [](U a, U b, U) { return a * b; } } },
    { "v_mul_hi_u32", { 2, [](U a, U b, U) { return U(uint64_t(a) * b >> 32); } } },
    { "v_mul_u32_u24", { 2, [](U a, U b, U) { return (a & 0xFFFFFF) * (b & 0xFFFFFF); } } },
    { "v_mul_hi_u32_u24", { 2, [](U a, U b, U) { return U(uint64_t(a & 0xFFFFFF) * (b & 0xFFFFFF) >> 32); } } },
    { "v_min_i32", { 2, [](U a, U b, U) { return U(min(I(a), I(b))); } } },
    { "v_max_i32", { 2, [](U a, U b, U) { return U(max(I(a), I(b))); } } },
    { "v_min_u32", { 2, [](U a, U b, U) { return min(a, b); } } },
    { "v_max_u32", { 2, [](U a, U b, U) { return max(a, b); } } },
    { "v_max3_i32", { 3, [](U a, U b, U c) { return U(max({ I(a), I(b), I(c) })); } } },
    { "v_med3_i32", { 3, [](U a, U b, U c) { return U(max(min(I(a), I(b)), min(max(I(a), I(b)), I(c)))); } } },
    { "v_dot4_i32_i8", { 3, [](U a, U b, U c) { return Dot(a, b) + c; } } },
    { "v_cvt_f32_i32", { 1, [](U a, U, U) { return B(float(I(a))); } } },
    { "v_cvt_f32_u32", { 1, [](U a, U, U) { return B(float(a)); } } },
    { "v_cvt_i32_f32", { 1, [](U a, U, U) { return U(ToInt<I>(a)); } } },
    { "v_cvt_u32_f32", { 1, [](U a, U, U) { return ToInt<U>(a); } } },
    { "v_rcp_f32", { 1, [](U a, U, U) { return B(1.0f / Fl(a)); } } },
    { "v_mul_f32", { 2, [](U a, U b, U) { return B(Fl(a) * Fl(b)); } } },
    { "v_sub_f32", { 2, [](U a, U b, U) { return B(Fl(a) - Fl(b)); } } },
    { "v_max_f32", { 2, [](U a, U b, U) { return B(fmax(Fl(a), Fl(b))); } } },
    { "v_med3_f32", { 3, [](U a, U b, U c) { return B(fmax(fmin(Fl(a), Fl(b)), fmin(fmax(Fl(a), Fl(b)), Fl(c)))); } } },
    { "v_fma_f32", { 3, [](U a, U b, U c) { return B(fma(Fl(a), Fl(b), Fl(c))); } } },
    { "v_fmamk_f32", { 3, [](U a, U k, U c) { return B(fma(Fl(a), Fl(k), Fl(c))); } } },
};

// Of two 16-bit halves
const map<string, pair<U, Fn>> Packed{
    { "v_pk_add_u16", { 2, [](U a, U b, U) { return a + b; } } },
    { "v_pk_mad_u16", { 3, [](U a, U b, U c) { return a * b + c; } } },
    { "v_pk_mad_i16", { 3, [](U a, U b, U c) { return a * b + c; } } },
    { "v_pk_ashrrev_i16", { 2, [](U a, U b, U) { return U(I(int16_t(b)) >> (a & 15)); } } },
    { "v_pk_lshrrev_b16", { 2, [](U a, U b, U) { return (b & 0xFFFF) >> (a & 15); } } },
    { "v_pk_min_i16", { 2, [](U a, U b, U) { return U(min(I(int16_t(a)), I(int16_t(b)))); } } },
    { "v_pk_max_i16", { 2, [](U a, U b, U) { return U(max(I(int16_t(a)), I(int16_t(b)))); } } },
};

const map<string, bool (*)(U, U)> Compares{
    { "gt_u32", [](U a, U b) { return a > b; } }, { "ge_u32", [](U a, U b) { return a >= b; } },
    { "lt_u32", [](U a, U b) { return a < b; } }, { "le_u32", [](U a, U b) { return a <= b; } },
    { "eq_u32", [](U a, U b) { return a == b; } }, { "ne_u32", [](U a, U b) { return a != b; } },
    { "gt_i32", [](U a, U b) { return I(a) > I(b); } }, { "ge_i32", [](U a, U b) { return I(a) >= I(b); } },
    { "lt_i32", [](U a, U b) { return I(a) < I(b); } }, { "le_i32", [](U a, U b) { return I(a) <= I(b); } },
    { "eq_i32", [](U a, U b) { return a == b; } },
};

void Scalar(Wave& w, const Operand& o, U x, U part = 0)
{
    if (o.kind != Operand::Scalar || o.value + part > 127) Fail("scalar output");
    if (o.value + part != Null) w.s[o.value + part] = x;
}

// A scalar instruction: the result and the condition it leaves
using ScalarFn = pair<U, bool> (*)(U, U, bool);
const map<string, ScalarFn> Scalars{
    { "s_add_u32", [](U a, U b, bool) { return pair{ a + b, a + b < a }; } },
    { "s_addc_u32", [](U a, U b, bool c) { const uint64_t x = uint64_t(a) + b + c; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_add_i32", [](U a, U b, bool) { return pair{ a + b, bool((~(a ^ b) & (a ^ (a + b))) >> 31) }; } },
    { "s_sub_u32", [](U a, U b, bool) { return pair{ a - b, b > a }; } },
    { "s_sub_i32", [](U a, U b, bool) { return pair{ a - b, bool(((a ^ b) & (a ^ (a - b))) >> 31) }; } },
    { "s_and_b32", [](U a, U b, bool) { return pair{ a & b, (a & b) != 0 }; } },
    { "s_or_b32", [](U a, U b, bool) { return pair{ a | b, (a | b) != 0 }; } },
    { "s_xor_b32", [](U a, U b, bool) { return pair{ a ^ b, (a ^ b) != 0 }; } },
    { "s_andn2_b32", [](U a, U b, bool) { return pair{ a & ~b, (a & ~b) != 0 }; } },
    { "s_lshl_b32", [](U a, U b, bool) { return pair{ a << (b & 31), a << (b & 31) != 0 }; } },
    { "s_lshr_b32", [](U a, U b, bool) { return pair{ a >> (b & 31), a >> (b & 31) != 0 }; } },
    { "s_nand_b32", [](U a, U b, bool) { return pair{ ~(a & b), ~(a & b) != 0 }; } },
    { "s_absdiff_i32", [](U a, U b, bool) { const U x = I(a) < I(b) ? b - a : a - b; return pair{ x, x != 0 }; } },
    { "s_mul_i32", [](U a, U b, bool c) { return pair{ a * b, c }; } },
    { "s_mul_hi_u32", [](U a, U b, bool c) { return pair{ U(uint64_t(a) * b >> 32), c }; } },
    { "s_min_u32", [](U a, U b, bool) { return pair{ min(a, b), a < b }; } },
    { "s_max_u32", [](U a, U b, bool) { return pair{ max(a, b), a >= b }; } },
    { "s_cselect_b32", [](U a, U b, bool c) { return pair{ c ? a : b, c }; } },
    { "s_bfe_u32", [](U a, U b, bool) { const U n = b >> 16 & 127, x = n ? n < 32 ? a >> (b & 31) & ((1u << n) - 1) : a >> (b & 31) : 0; return pair{ x, x != 0 }; } },
    { "s_lshl1_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 1) + b; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_lshl2_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 2) + b; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_lshl3_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 3) + b; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_lshl4_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 4) + b; return pair{ U(x), x >> 32 != 0 }; } },
};

U Dwords(const string& name)
{
    const auto at = name.find("dword");
    const auto x = name.find('x', at);
    return x == string::npos ? 1 : U(stoul(name.substr(x + 1)));
}

struct Descriptor { uint64_t va; U bytes; };
Descriptor Described(const Wave& w, const Op& op, const Operand& o)
{
    if (o.kind != Operand::Scalar || o.count != 4) Fail("descriptor of " + op.text);
    const U* d = w.s + o.value;
    // A raw buffer: no stride, no swizzle, bounds in bytes
    if (d[3] != LastWord || d[1] >> 16) Fail("not a descriptor in " + op.text);
    return { uint64_t(d[1]) << 32 | d[0], d[2] };
}

function<void(Wave&, const Op&)> Compile(Op& op)
{
    if (More) if (auto run = More(op)) return run;
    string n = op.name;
    const auto ends = [&](const char* e) { return n.ends_with(e); };
    const bool sdwa = ends("_sdwa");
    if (ends("_e32") || ends("_e64")) n.resize(n.size() - 4);
    if (sdwa) n.resize(n.size() - 5);
    if (n == "s_waitcnt" || n == "s_waitcnt_depctr" || n == "s_nop" || n == "s_clause" || n == "s_inst_prefetch" || n == "s_code_end")
        return [](Wave&, const Op&) {};
    if (n == "s_endpgm") return [](Wave& w, const Op&) { w.done = true; };
    if (n == "s_barrier") return [](Wave& w, const Op&) { w.waiting = true; };
    if (n == "s_branch") return [](Wave& w, const Op& o) { w.pc = o.target; };
    if (n == "s_cbranch_scc0") return [](Wave& w, const Op& o) { if (!w.scc) w.pc = o.target; };
    if (n == "s_cbranch_scc1") return [](Wave& w, const Op& o) { if (w.scc) w.pc = o.target; };
    if (n == "s_cbranch_execz") return [](Wave& w, const Op& o) { if (!w.s[Exec]) w.pc = o.target; };
    if (n == "s_cbranch_execnz") return [](Wave& w, const Op& o) { if (w.s[Exec]) w.pc = o.target; };
    if (n == "s_cbranch_vccz") return [](Wave& w, const Op& o) { if (!w.s[Vcc]) w.pc = o.target; };
    if (n == "s_movk_i32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], U(I(int16_t(Read(w, o.args[1], 0))))); };
    if (n == "s_mov_b32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], Read(w, o.args[1], 0)); };
    if (n == "s_mov_b64") return [](Wave& w, const Op& o)
        {
            const U a = Read(w, o.args[1], 0), b = Read(w, o.args[1], 0, 1);
            Scalar(w, o.args[0], a);
            Scalar(w, o.args[0], b, 1);
        };
    if (n == "s_not_b32") return [](Wave& w, const Op& o) { const U x = ~Read(w, o.args[1], 0); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n == "s_mulk_i32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], Read(w, o.args[0], 0) * U(I(int16_t(Read(w, o.args[1], 0))))); };
    if (n == "s_bitcmp0_b32") return [](Wave& w, const Op& o) { w.scc = !(Read(w, o.args[0], 0) >> (Read(w, o.args[1], 0) & 31) & 1); };
    if (n == "s_bitcmp1_b32") return [](Wave& w, const Op& o) { w.scc = Read(w, o.args[0], 0) >> (Read(w, o.args[1], 0) & 31) & 1; };
    if (n.starts_with("s_cmp_"))
    {
        string c = n.substr(6);
        if (c.starts_with("lg_")) c = "ne_u32";
        return [f = Compares.at(c)](Wave& w, const Op& o) { w.scc = f(Read(w, o.args[0], 0), Read(w, o.args[1], 0)); };
    }
    if (const auto it = Scalars.find(n); it != Scalars.end())
        return [f = it->second](Wave& w, const Op& o)
            {
                const auto [x, c] = f(Read(w, o.args[1], 0), Read(w, o.args[2], 0), w.scc);
                Scalar(w, o.args[0], x);
                w.scc = c;
            };
    if (n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword"))
        return [count = Dwords(n), buffer = n.starts_with("s_buffer")](Wave& w, const Op& o)
            {
                U offset = Read(w, o.args[2], 0) + Mod(o, "offset");
                vector<U> x(count);
                if (offset & 3) Fail("misaligned " + o.text);
                if (buffer)
                {
                    const auto d = Described(w, o, o.args[1]);
                    for (U i = 0; i < count; i++)
                        if (uint64_t(offset) + 4 * i + 4 <= d.bytes)
                        {
                            const U* p = w.memory->At(d.va + offset + 4 * i, 1);
                            if (!p) Fail("address of " + o.text);
                            x[i] = *p;
                        }
                        else
                            w.memory->outside++;
                }
                else
                {
                    const uint64_t va = uint64_t(Read(w, o.args[1], 0, 1)) << 32 | Read(w, o.args[1], 0);
                    const U* p = w.memory->At(va + offset, count);
                    if (!p) Fail("address of " + o.text);
                    copy_n(p, count, x.begin());
                }
                for (U i = 0; i < count; i++)
                    Scalar(w, o.args[0], x[i], i);
            };
    if (n.starts_with("buffer_load_dword") || n.starts_with("buffer_store_dword"))
        return [count = Dwords(n), store = n.starts_with("buffer_store")](Wave& w, const Op& o)
            {
                if (!o.mods.contains("offen")) Fail("addressing of " + o.text);
                const auto d = Described(w, o, o.args[2]);
                const U base = Read(w, o.args[3], 0), more = Mod(o, "offset");
                for (U l = 0; l < Lanes; l++)
                {
                    if (!(w.s[Exec] >> l & 1)) continue;
                    const uint64_t offset = U(Read(w, o.args[1], l) + more); // wraps: ACO's optimizer relies on it for raw buffers (vaddr_prevent_overflow)
                    if ((offset + base) & 3) Fail("misaligned " + o.text);
                    for (U i = 0; i < count; i++)
                    {
                        const bool in = offset + 4 * i + 4 <= uint64_t(d.bytes) - base;
                        U* p = in ? w.memory->At(d.va + base + offset + 4 * i, 1) : nullptr;
                        if (in && !p) Fail("address of " + o.text);
                        if (store && !in) Fail("store outside the buffer");
                        w.memory->outside += !in;
                        auto& r = w.v.at(o.args[0].value + i)[l];
                        if (store) *p = r;
                        else r = in ? *p : 0;
                    }
                }
            };
    if (n.starts_with("ds_") && !n.starts_with("ds_write2"))
    {
        const bool store = n.starts_with("ds_write"), two = n.starts_with("ds_read2");
        const U count = ends("b128") ? 4 : ends("b64") ? 2 : 1, stride = n.starts_with("ds_read2st64") ? 256 : 4;
        return [=](Wave& w, const Op& o)
            {
                for (U l = 0; l < Lanes; l++)
                {
                    if (!(w.s[Exec] >> l & 1)) continue;
                    const U base = Read(w, o.args[store ? 0 : 1], l);
                    for (U i = 0; i < (two ? 2 : count); i++)
                    {
                        const U at = two ? base + Mod(o, i ? "offset1" : "offset0") * stride : base + Mod(o, "offset") + 4 * i;
                        if ((two ? at & 3 : (base + Mod(o, "offset")) & (count * 4 - 1)) || at / 4 >= w.lds->size())
                            Fail("shared memory address of " + o.text);
                        auto& m = (*w.lds)[at / 4];
                        if (store) m = Read(w, o.args[1], l, i);
                        else w.v.at(o.args[0].value + i)[l] = m;
                    }
                }
            };
    }
    // ACO tests bits with it: 0x7c01 is a signaling NaN, the class of bit 0
    if (n == "v_cmp_class_f16") return [](Wave& w, const Op& o)
        {
            U mask = 0;
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                {
                    if (Read(w, o.args[1], l) != 0x7C01) Fail("value of " + o.text);
                    mask |= (Read(w, o.args[2], l) & 1) << l;
                }
            Scalar(w, o.args[0], mask);
        };
    if (n.starts_with("v_cmpx_") || n.starts_with("v_cmp_"))
    {
        const bool x = n.starts_with("v_cmpx_");
        return [x, f = Compares.at(n.substr(x ? 7 : 6))](Wave& w, const Op& o)
            {
                U mask = 0;
                for (U l = 0; l < Lanes; l++)
                    if (w.s[Exec] >> l & 1)
                        mask |= U(f(Read(w, o.args[x ? 0 : 1], l), Read(w, o.args[x ? 1 : 2], l))) << l;
                if (x) w.s[Exec] = mask;
                else Scalar(w, o.args[0], mask);
            };
    }
    if (n == "v_cndmask_b32") return [](Wave& w, const Op& o)
        {
            const U mask = Read(w, o.args[3], 0);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                    w.v.at(o.args[0].value)[l] = Read(w, o.args[mask >> l & 1 ? 2 : 1], l);
        };
    if (n == "s_addk_i32") return [](Wave& w, const Op& o) { U a = Read(w, o.args[0], 0), b = U(I(int16_t(Read(w, o.args[1], 0)))); w.scc = (~(a ^ b) & (a ^ (a + b))) >> 31; Scalar(w, o.args[0], a + b); };
    if (n == "s_bitset0_b32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], Read(w, o.args[0], 0) & ~(1u << (Read(w, o.args[1], 0) & 31))); };
    if (n == "v_mad_u16") {
        array<bool,4> hi{}; if (op.mods.contains("op_sel")) for (U i = 0; i < 4; i++) hi[i] = op.mods["op_sel"].at(1 + 2 * i) == '1';
        return [hi](Wave& w, const Op& o) { for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) {
            U x[3]; for (U i = 0; i < 3; i++) { x[i] = Read(w, o.args[1 + i], l); x[i] = hi[i] ? x[i] >> 16 : x[i] & 0xFFFF; }
            U q = (x[0] * x[1] + x[2]) & 0xFFFF; auto& d = w.v.at(o.args[0].value)[l];
            d = hi[3] ? (d & 0xFFFF) | q << 16 : (d & 0xFFFF0000) | q; } }; }
    if (n == "v_mad_u32_u16") return [](Wave& w, const Op& o) { if (o.mods.size()) Fail(o.text); for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1)
            w.v.at(o.args[0].value)[l] = (Read(w, o.args[1], l) & 0xFFFF) * (Read(w, o.args[2], l) & 0xFFFF) + Read(w, o.args[3], l); };
    if (n == "v_subrev_co_u32" || n == "v_subrev_co_ci_u32" || n == "v_add_co_ci_u32") return [sub = n[2] == 's', ci = n.find("_ci_") != string::npos](Wave& w, const Op& o) {
            U in = ci ? Read(w, o.args[4], 0) : 0, out = 0; for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) {
                uint64_t a = Read(w, o.args[2], l), b = Read(w, o.args[3], l), c = in >> l & 1; uint64_t q = sub ? b - a - c : a + b + c;
                out |= U(sub ? b < a + c : q >> 32 != 0) << l; w.v.at(o.args[0].value)[l] = U(q); } Scalar(w, o.args[1], out); };
    if (n.starts_with("ds_write2")) return [st = n.starts_with("ds_write2st64") ? 256u : 4u](Wave& w, const Op& o) { for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) for (U i = 0; i < 2; i++) {
            U at = Read(w, o.args[0], l) + Mod(o, i ? "offset1" : "offset0") * st; if (at & 3 || at / 4 >= w.lds->size()) Fail("lds " + o.text); (*w.lds)[at / 4] = Read(w, o.args[1 + i], l); } };
    if (n == "v_readfirstlane_b32") return [](Wave& w, const Op& o)
        { Scalar(w, o.args[0], Read(w, o.args[1], w.s[Exec] ? U(countr_zero(w.s[Exec])) : 0)); };
    if (n == "v_lshrrev_b64") return [](Wave& w, const Op& o)
        {
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                {
                    const uint64_t x = (uint64_t(Read(w, o.args[2], l, 1)) << 32 | Read(w, o.args[2], l)) >> (Read(w, o.args[1], l) & 63);
                    w.v.at(o.args[0].value)[l] = U(x);
                    w.v.at(o.args[0].value + 1)[l] = U(x >> 32);
                }
        };
    if (n == "v_dot4c_i32_i8") return [](Wave& w, const Op& o)
        {
            auto& d = w.v.at(o.args[0].value);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                    d[l] += Dot(Read(w, o.args[1], l), Read(w, o.args[2], l));
        };
    if (const auto it = Packed.find(n); it != Packed.end())
    {
        array<bool, 3> high{ true, true, true };
        if (const auto m = op.mods.find("op_sel_hi"); m != op.mods.end())
            for (U i = 0; i < it->second.first; i++)
                high[i] = m->second.at(1 + 2 * i) == '1';
        return [high, args = it->second.first, f = it->second.second](Wave& w, const Op& o)
            {
                for (U l = 0; l < Lanes; l++)
                    if (w.s[Exec] >> l & 1)
                    {
                        U lo[3]{}, hi[3]{};
                        for (U i = 0; i < args; i++)
                        {
                            const U x = Read(w, o.args[1 + i], l);
                            lo[i] = x & 0xFFFF, hi[i] = high[i] ? x >> 16 : x & 0xFFFF;
                        }
                        w.v.at(o.args[0].value)[l] = (f(lo[0], lo[1], lo[2]) & 0xFFFF) | f(hi[0], hi[1], hi[2]) << 16;
                    }
            };
    }
    if (const auto it = Vector.find(n); it != Vector.end())
    {
        const auto sel = [&](const char* m) { const auto i = op.mods.find(m); return i == op.mods.end() ? string("DWORD") : i->second; };
        const string dst = sel("dst_sel"), src[3]{ sel("src0_sel"), sel("src1_sel"), "DWORD" };
        if (sdwa && op.mods.contains("dst_unused") && op.mods["dst_unused"] != "UNUSED_PAD") Fail(op.text);
        if (op.args.size() != it->second.first + 1) Fail("operands of " + op.text);
        return [=, args = it->second.first, f = it->second.second](Wave& w, const Op& o)
            {
                auto& d = w.v.at(o.args[0].value);
                for (U l = 0; l < Lanes; l++)
                    if (w.s[Exec] >> l & 1)
                    {
                        U x[3]{};
                        for (U i = 0; i < args; i++)
                        {
                            x[i] = Read(w, o.args[1 + i], l);
                            if (sdwa) x[i] = Select(x[i], src[i], o.args[1 + i].sext);
                        }
                        U r = f(x[0], x[1], x[2]);
                        if (dst != "DWORD") r = dst[0] == 'B' ? (r & 0xFF) << (8 * (dst.back() - '0')) : (r & 0xFFFF) << (16 * (dst.back() - '0'));
                        d[l] = r;
                    }
            };
    }
    Fail("no emulation of " + op.text);
}

Operand Parse(string t, const string& text)
{
    Operand o;
    if (t.starts_with("sext(")) { o = Parse(t.substr(5, t.size() - 6), text); o.sext = true; return o; }
    if (t.size() > 1 && t[0] == '-' && !isdigit(t[1])) { o = Parse(t.substr(1), text); o.neg = true; return o; }
    if (t[0] == '|') { o = Parse(t.substr(1, t.size() - 2), text); o.abs = true; return o; }
    if (const map<string, U> named{ { "vcc_lo", Vcc }, { "vcc_hi", Vcc + 1 }, { "m0", M0 }, { "null", Null }, { "exec_lo", Exec }, { "exec_hi", Exec + 1 }, { "vcc", Vcc } };
        named.contains(t))
        return { Operand::Scalar, named.at(t) };
    if ((t[0] == 's' || t[0] == 'v') && t.size() > 1)
    {
        o.kind = t[0] == 's' ? Operand::Scalar : Operand::Vector;
        if (t[1] == '[')
        {
            o.value = U(stoul(t.substr(2)));
            o.count = U(stoul(t.substr(t.find(':') + 1))) - o.value + 1;
        }
        else
            o.value = U(stoul(t.substr(1)));
        return o;
    }
    if (t.starts_with("0x")) return { Operand::Constant, U(stoul(t, nullptr, 16)) };
    if (t.find('.') != string::npos) return { Operand::Constant, bit_cast<U>(stof(t)) };
    if (isdigit(t[0]) || t[0] == '-') return { Operand::Constant, U(stol(t)) };
    Fail("operand " + t + " of " + text);
}

struct Line { U address; string text; };
vector<Line> DisassembleAsItIs(const string& file)
{
    vector<Line> lines;
    FILE* p = popen(("llvm-objdump -d --mcpu=" + Cpu + " " + file).c_str(), "r");
    if (!p) Fail("llvm-objdump");
    char buffer[1024];
    while (fgets(buffer, sizeof(buffer), p))
    {
        string l = buffer;
        const auto at = l.rfind("// ");
        if (l[0] != '\t' || at == string::npos) continue;
        string text = l.substr(1, at - 1);
        while (!text.empty() && isspace(text.back())) text.pop_back();
        lines.push_back({ U(stoul(l.substr(at + 2), nullptr, 16)), text });
    }
    if (pclose(p) || lines.empty()) Fail("llvm-objdump of " + file);
    return lines;
}

// Where an instruction has no second or third operand, Mesa 26 writes the constant 0 (0x80), which the graphics card doesn't read. Ubuntu 24.04's LLVM knows the
// instruction only with 0 bits there, so it gets them: the file is changed until every instruction is known, and a change that isn't in one of those is taken back
vector<Line> Disassemble(const string& file)
{
    vector<unsigned char> bytes;
    if (FILE* f = fopen(file.c_str(), "rb"))
    {
        for (int c; (c = fgetc(f)) != EOF;) bytes.push_back(static_cast<unsigned char>(c));
        fclose(f);
    }
    const auto get = [&](size_t at) { U x = 0; if (at + 4 > bytes.size()) Fail("the end of " + file); memcpy(&x, &bytes[at], 4); return x; };
    // The code is the one section that runs (ELF64)
    size_t from = 0, size = 0;
    for (U i = 0; i < (get(60) & 0xFFFF); i++)
        if (const size_t section = get(40) + i * 64ull; get(section + 8) & 4) from = get(section + 24), size = get(section + 32);
    static map<string, map<U, int>> all; // the instructions' numbers, and how many operands they don't have
    auto& without = all[Cpu];
    map<U, U> changed; // where, and what was there
    set<U> others;     // the same number inside another instruction
    const auto number = [](U x) { return x >> 26 == 0x35 ? x >> 16 : x >> 24 == 0xCC ? x >> 16 & 0xFF7F : 0; };
    for (;;)
    {
        for (size_t at = from; at + 8 <= from + size; at += 4)
        {
            const auto it = without.find(number(get(at)));
            if (it == without.end() || others.contains(U(at - from))) continue;
            U x = get(at + 4);
            const U before = x;
            if ((x >> 18 & 0x1FF) == 0x80) x &= ~(0x1FFu << 18);
            if (it->second >= 2 && !(x >> 18 & 0x1FF) && (x >> 9 & 0x1FF) == 0x80) x &= ~(0x1FFu << 9);
            if (x == before) continue;
            memcpy(&bytes[at + 4], &x, 4);
            changed.insert({ U(at - from), before });
        }
        FILE* const f = fopen(file.c_str(), "wb");
        if (!f || fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size() || fclose(f)) Fail("writing " + file);
        auto lines = DisassembleAsItIs(file);
        const auto unknown = ranges::find_if(lines, [&](const Line& l) { return l.text.starts_with(".long") && number(get(from + l.address)); });
        if (unknown != lines.end() && ++without[number(get(from + unknown->address))] <= 2) continue;
        // Behind RDNA 2's loads that aco_rdna2_test.cpp has to put right first, LLVM may be out of step
        if (!ranges::any_of(lines, [](const Line& l) { return l.text.starts_with(".long 0xf4") || l.text.starts_with(".long 0xe0"); }))
            for (const auto& [at, before] : changed)
                if (!ranges::any_of(lines, [&](const Line& l) { return l.address == at; })) memcpy(&bytes[from + at + 4], &before, 4), others.insert(at);
        if (!erase_if(changed, [&](const auto& c) { return others.contains(c.first); })) return lines;
    }
}

struct Program { vector<Op> ops; U threads, vgprs, lds; };

void Group(const Program& p, Memory& memory, U gx, U gy, mt19937& random)
{
    // What isn't an argument has any value
    vector<U> lds(p.lds / 4);
    for (auto& x : lds) x = random();
    vector<Wave> waves(p.threads / Lanes);
    for (U i = 0; i < waves.size(); i++)
    {
        auto& w = waves[i];
        for (auto& s : w.s) s = random();
        w.v.resize(p.vgprs);
        for (auto& v : w.v) for (auto& x : v) x = random();
        w.s[16] = gx, w.s[17] = gy, w.s[18] = 0;
        w.s[19] = U(waves.size()) | i << 6 | U(i == 0) << 31;
        w.s[Exec] = ~0u;
        for (U l = 0; l < Lanes; l++) w.v[0][l] = i * Lanes + l;
        w.memory = &memory;
        w.lds = &lds;
        if (Start) Start(w, i, gx, gy);
    }
    for (U left = U(waves.size()); left;)
    {
        U waiting = 0;
        for (auto& w : waves)
        {
            while (!w.done && !w.waiting)
            {
                const auto& op = p.ops.at(w.pc++);
                op.run(w, op);
                w.s[Null] = 0;
            }
            waiting += w.waiting;
        }
        left = 0;
        for (auto& w : waves) left += !w.done;
        if (waiting != left) Fail("waves that wait for ones that ended");
        for (auto& w : waves) w.waiting = false;
    }
}

struct Shape { U in, out; char kind; int lo; };
constexpr Shape Layers[]{ { 16, 16, 'p', 0 }, { 16, 32, 'p', 0 }, { 32, 64, 'p', 0 }, { 64, 128, 'p', 0 }, { 128, 64, 'c', 0 },
    { 64, 64, 'c', 0 }, { 64, 32, 'c', -128 }, { 32, 32, 'u', 0 }, { 32, 16, 'c', -128 }, { 16, 16, 'u', 0 }, { 16, 16, 'c', -128 }, { 16, 16, 'u', 0 } };

struct Tensor { U width, height, padded, rows, bytes; };

// PortUNetConvDot.comp's math for output channel oc of pixel (x, y)
struct Reference
{
    const Shape& s;
    const Tensor &in, &out, &skip;
    const vector<U> &input, &weights, &params, &skips;
    U W, H;
    vector<U> up; // the up layer's input: [block][y + 1][x + 1] of 4 words

    static I Byte(const vector<U>& b, U dword, U k) { return dword < b.size() ? int8_t(b[dword] >> (8 * k)) : 0; }
    void Upsample()
    {
        up.assign(s.in / 16 * (H + 2) * (W + 2) * 4, 0);
        for (U cb = 0; cb < s.in / 16; cb++)
            for (U y = 0; y < H; y++)
                for (U x = 0; x < W; x++)
                    for (U c = 0; c < 16; c++)
                    {
                        const auto low = [&](U py, U px) { return Byte(input, ((cb * in.rows + py) * in.padded + px) * 4 + c / 4, c % 4); };
                        const U ny = y / 2 + 1, nx = x / 2 + 1, fy = y & 1 ? ny + 1 : ny - 1, fx = x & 1 ? nx + 1 : nx - 1;
                        const I sum = low(ny, nx) * 9 + low(fy, fx) + (low(fy, nx) + low(ny, fx)) * 3;
                        const I a = Byte(skips, ((cb * skip.rows + y + 1) * skip.padded + x + 1) * 4 + c / 4, c % 4);
                        up[((cb * (H + 2) + y + 1) * (W + 2) + x + 1) * 4 + c / 4] |= U(clamp(a + sum / 16, 0, 127)) << (8 * (c % 4));
                    }
    }
    I Sum(U cx, U cy, U oc) const
    {
        const U blocks = s.in / 16;
        I sum = 0;
        for (U tap = 0; tap < 9; tap++)
            for (U cb = 0; cb < blocks; cb++)
            {
                const U pixel = s.kind == 'u' ? (cb * (H + 2) + cy + tap / 3) * (W + 2) + cx + tap % 3 :
                    (cb * in.rows + cy + tap / 3) * in.padded + cx + tap % 3;
                const auto& a = s.kind == 'u' ? up : input;
                const U tile = oc / 16 * 9 * blocks * 64 + (tap * blocks + cb) * 64 + oc % 16 * 4;
                for (U d = 0; d < 4; d++)
                    sum += I(Dot(pixel * 4 + d < a.size() ? a[pixel * 4 + d] : 0, tile + d < weights.size() ? weights[tile + d] : 0));
            }
        return sum;
    }
    U Output(U x, U y, U oc) const
    {
        I sum;
        if (s.kind == 'p')
            sum = max(max(Sum(2 * x, 2 * y, oc), Sum(2 * x + 1, 2 * y, oc)), max(Sum(2 * x, 2 * y + 1, oc), Sum(2 * x + 1, 2 * y + 1, oc)));
        else
            sum = Sum(x, y, oc);
        const float f = fma(float(sum), F(params[oc]), F(params[s.out + oc]));
        return U(clamp(I(f), s.lo, 127)) & 0xFF;
    }
};

// ---- GFX11 and GFX12

struct Texture { U width, height; vector<U> data; };
vector<Texture> Textures;
U GroupZ = 0;
constexpr uint64_t VaCode = 0x2345'7000'0000; // in the same 4 GB as the tables, as the driver has them
constexpr U Ttmp0 = 108, Scc = 127; // where src_scc is put for an instruction that reads it

string Replaced(string s, const char* a, const char* b) { if (const auto at = s.find(a); at != string::npos) s.replace(at, strlen(a), b); return s; }

// ---- What the kernel with the composition (TailCompose) has more: floats of 16 and 32 bits, the sampler and memory by address
float FromHalf(U h) { const U e = h >> 10 & 31, m = h & 1023; if (e == 31) Fail("a half that isn't finite"); const float f = e ? ldexp(float(m | 1024), int(e) - 25) : ldexp(float(m), -24); return h >> 15 & 1 ? -f : f; }
U ToHalf16(float f) // to the nearest, the even one of two
{
    const U sign = signbit(f) ? 0x8000 : 0;
    const float a = fabs(f);
    if (!(a < 65520.0f)) Fail("a half that isn't finite");
    if (a < 0x1p-14f) return sign | U(nearbyint(a * 0x1p24f));
    int e; const float m = frexp(a, &e); // 0.5 to 1
    const U q = U(nearbyint(m * 2048.0f));
    return sign | ((U(e + 14) << 10) + (q - 1024));
}
// Operand i as a float. half: 16 bits, high: of its upper half
float FloatOf(const Wave& w, Operand o, U l, bool half, bool high)
{
    const bool neg = exchange(o.neg, false), abs = exchange(o.abs, false);
    if (half && o.kind == Operand::Vector && o.value & 128) o.value &= 127, high = true;
    const U x = Read(w, o, l);
    // An inline constant is of the instruction's size, and Parse gives it as 32 bits
    float f = !half || (o.kind == Operand::Constant && x > 0xFFFF) ? Fl(x) : FromHalf(high ? x >> 16 : x & 0xFFFF);
    if (abs) f = fabs(f);
    return neg ? -f : f;
}
bool Selected(const Op& o, const char* mod, U i, bool otherwise)
{
    const auto it = o.mods.find(mod);
    return it == o.mods.end() ? otherwise : it->second.at(1 + 2 * i) == '1';
}

function<void(Wave&, const Op&)> FloatOps(Op& op, bool gfx12)
{
    string n = op.name;
    if (n.ends_with("_e32") || n.ends_with("_e64")) n.resize(n.size() - 4);
    if (n.starts_with("v_dual_")) n = "v_" + n.substr(7);
    const bool clamped = op.mods.contains("clamp");
    const auto each = [](auto f) { return [f](Wave& w, const Op& o) { for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) f(w, o, l); }; };
    using F3 = float (*)(float, float, float);
    static const map<string, pair<U, F3>> floats{
        { "v_add_f32", { 2, [](float a, float b, float) { return a + b; } } }, { "v_sub_f32", { 2, [](float a, float b, float) { return a - b; } } },
        { "v_subrev_f32", { 2, [](float a, float b, float) { return b - a; } } }, { "v_mul_f32", { 2, [](float a, float b, float) { return a * b; } } },
        { "v_max_f32", { 2, [](float a, float b, float) { return fmax(a, b); } } }, { "v_max_num_f32", { 2, [](float a, float b, float) { return fmax(a, b); } } },
        { "v_fma_f32", { 3, [](float a, float b, float c) { return fma(a, b, c); } } }, { "v_fmaak_f32", { 3, [](float a, float b, float c) { return fma(a, b, c); } } },
        { "v_floor_f32", { 1, [](float a, float, float) { return floor(a); } } }, { "v_fract_f32", { 1, [](float a, float, float) { return min(a - floor(a), 0x1.fffffep-1f); } } },
        { "v_exp_f32", { 1, [](float a, float, float) { return exp2(a); } } },
        { "v_add_f16", { 2, [](float a, float b, float) { return a + b; } } }, { "v_sub_f16", { 2, [](float a, float b, float) { return a - b; } } },
        { "v_mul_f16", { 2, [](float a, float b, float) { return a * b; } } }, { "v_fma_f16", { 3, [](float a, float b, float c) { return fma(a, b, c); } } } };
    if (const auto it = floats.find(n); it != floats.end() && op.args.size() == it->second.first + 1)
        return each([=, f = it->second.second, count = it->second.first, half = n.ends_with("16")](Wave& w, const Op& o, U l)
            {
                float x[3]{};
                for (U i = 0; i < count; i++) x[i] = FloatOf(w, o.args[1 + i], l, half, Selected(o, "op_sel", i, false));
                float r = f(x[0], x[1], x[2]);
                if (clamped) r = r > 0.0f ? min(r, 1.0f) : 0.0f;
                U at = o.args[0].value;
                const bool high = half && ((at & 128) || Selected(o, "op_sel", count, false));
                auto& d = w.v.at(half ? at & 127 : at)[l];
                d = !half ? B(r) : high ? (d & 0xFFFF) | ToHalf16(r) << 16 : (d & 0xFFFF0000) | ToHalf16(r);
            });
    if (n == "v_fmac_f16") return each([=](Wave& w, const Op& o, U l)
        {
            auto& d = w.v.at(o.args[0].value & 127)[l];
            const bool high = o.args[0].value & 128;
            const U r = ToHalf16(fma(FloatOf(w, o.args[1], l, true, false), FloatOf(w, o.args[2], l, true, false), FromHalf(high ? d >> 16 : d & 0xFFFF)));
            d = high ? (d & 0xFFFF) | r << 16 : (d & 0xFFFF0000) | r;
        });
    if (n == "v_cvt_f16_f32") return each([=](Wave& w, const Op& o, U l)
        {
            auto& d = w.v.at(o.args[0].value & 127)[l];
            const bool high = o.args[0].value & 128 || Selected(o, "op_sel", 1, false);
            const U r = ToHalf16(FloatOf(w, o.args[1], l, false, false));
            d = high ? (d & 0xFFFF) | r << 16 : (d & 0xFFFF0000) | r;
        });
    if (n == "v_fma_mix_f32") return each([=](Wave& w, const Op& o, U l)
        {
            float x[3];
            for (U i = 0; i < 3; i++) x[i] = FloatOf(w, o.args[1 + i], l, Selected(o, "op_sel_hi", i, false), Selected(o, "op_sel", i, false));
            const float r = fma(x[0], x[1], x[2]);
            w.v.at(o.args[0].value)[l] = B(clamped ? r > 0.0f ? min(r, 1.0f) : 0.0f : r);
        });
    if (n == "v_pk_fma_f16" || n == "v_pk_add_f16" || n == "v_pk_mul_f16") return each([=, count = op.args.size() - 1](Wave& w, const Op& o, U l)
        {
            U r[2];
            for (U h = 0; h < 2; h++)
            {
                float x[3]{};
                for (U i = 0; i < count; i++)
                {
                    x[i] = FloatOf(w, o.args[1 + i], l, true, Selected(o, h ? "op_sel_hi" : "op_sel", i, h != 0));
                    if (Selected(o, h ? "neg_hi" : "neg_lo", i, false)) x[i] = -x[i];
                }
                r[h] = ToHalf16(n == "v_pk_fma_f16" ? fma(x[0], x[1], x[2]) : n == "v_pk_add_f16" ? x[0] + x[1] : x[0] * x[1]);
            }
            w.v.at(o.args[0].value)[l] = r[0] | r[1] << 16;
        });
    if (n == "v_pack_b32_f16") return each([=](Wave& w, const Op& o, U l)
        { w.v.at(o.args[0].value)[l] = ToHalf16(FloatOf(w, o.args[1], l, true, Selected(o, "op_sel", 0, false))) | ToHalf16(FloatOf(w, o.args[2], l, true, Selected(o, "op_sel", 1, false))) << 16; });
    if (n == "v_max_f32" || n == "v_max_num_f32") Fail(op.text);
    if ((n.starts_with("v_cmp_") || n.starts_with("v_cmpx_")) && n.ends_with("_f32"))
    {
        const bool x = n.starts_with("v_cmpx_");
        const string which = n.substr(x ? 7 : 6, n.size() - (x ? 7 : 6) - 4);
        static const map<string, bool (*)(float, float)> known{ { "lt", [](float a, float b) { return a < b; } }, { "gt", [](float a, float b) { return a > b; } },
            { "le", [](float a, float b) { return a <= b; } }, { "ge", [](float a, float b) { return a >= b; } }, { "nge", [](float a, float b) { return !(a >= b); } },
            { "ngt", [](float a, float b) { return !(a > b); } }, { "nle", [](float a, float b) { return !(a <= b); } }, { "nlt", [](float a, float b) { return !(a < b); } } };
        return [x, f = known.at(which)](Wave& w, const Op& o)
            {
                U mask = 0;
                for (U l = 0; l < Lanes; l++)
                    if (w.s[Exec] >> l & 1) mask |= U(f(FloatOf(w, o.args[x ? 0 : 1], l, false, false), FloatOf(w, o.args[x ? 1 : 2], l, false, false))) << l;
                if (x) w.s[Exec] = mask;
                else Scalar(w, o.args[0], mask);
            };
    }
    if (n == "v_lshlrev_b64") return each([=](Wave& w, const Op& o, U l)
        {
            const uint64_t x = (uint64_t(Read(w, o.args[2], l, 1)) << 32 | Read(w, o.args[2], l)) << (Read(w, o.args[1], l) & 63);
            w.v.at(o.args[0].value)[l] = U(x), w.v.at(o.args[0].value + 1)[l] = U(x >> 32);
        });
    if (n == "v_add_co_u32") return [](Wave& w, const Op& o)
        {
            U out = 0;
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                {
                    const uint64_t q = uint64_t(Read(w, o.args[2], l)) + Read(w, o.args[3], l);
                    out |= U(q >> 32) << l, w.v.at(o.args[0].value)[l] = U(q);
                }
            Scalar(w, o.args[1], out);
        };
    if (n == "s_or_not1_b32" || n == "s_orn2_b32") return [](Wave& w, const Op& o) { const U x = Read(w, o.args[1], 0) | ~Read(w, o.args[2], 0); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n.starts_with("global_load_"))
    {
        const bool byte = n.find("u8") != string::npos || n.find("i8") != string::npos, high = n.find("_hi_") != string::npos;
        const U count = byte ? 1 : U(stoul(n.substr(n.rfind('b') + 1))) / 32;
        if (byte && n.find("u8") == string::npos) Fail(op.text);
        return each([=, offset = op.mods.contains("offset") ? I(stol(op.mods.at("offset"))) : 0](Wave& w, const Op& o, U l)
            {
                // Either a 64-bit address, or one in scalar registers and 32 bits beside it
                const bool two = o.args.size() > 2 && o.args[2].kind == Operand::Scalar;
                const auto& base = o.args[two ? 2 : 1];
                if (base.count != 2 || (two && o.args[1].count != 1)) Fail("address of " + o.text);
                const uint64_t va = (uint64_t(Read(w, base, l, 1)) << 32 | Read(w, base, l)) + (two ? Read(w, o.args[1], l) : 0u) + offset;
                const U* p = w.memory->At(va & ~3ull, count);
                if (!p || (!byte && va & 3)) Fail("address of " + o.text);
                auto& d = w.v.at(o.args[0].value)[l];
                if (byte)
                {
                    const U x = *p >> (8 * (va & 3)) & 255;
                    d = high ? (d & 0xFFFF) | x << 16 : (d & 0xFFFF0000) | x;
                    return;
                }
                vector<U> x(p, p + count);
                for (U i = 0; i < count; i++) w.v.at(o.args[0].value + i)[l] = x[i];
            });
    }
    if (n == "image_sample_lz") return each([=](Wave& w, const Op& o, U l)
        {
            // args: data, one or two of coordinates, the image, the sampler: linear, and clamps at the edges (what it does in depth, bits 6 to 8, is all one)
            const U sampler = o.args.back().value, view = o.args[o.args.size() - 2].value;
            const U mask = Mod(o, "dmask");
            if ((w.s[sampler] & ~0x1C0u) != 0x12 || w.s[sampler + 2] != 0x08500000 || (mask != 15 && mask != 7) || !o.mods.contains("d16"))
                Fail("the sampler of " + o.text + ": " + to_string(w.s[sampler]) + " " + to_string(w.s[sampler + 2]));
            const auto& t = Textures.at(w.s[view]);
            const float u = Fl(Read(w, o.args[1], l)), v = o.args.size() == 5 ? Fl(Read(w, o.args[2], l)) : gfx12 && o.args[1].count == 1 ? Fl(w.v[0][l]) : Fl(Read(w, o.args[1], l, 1));
            const float x = u * t.width - 0.5f, y = v * t.height - 0.5f, fx = x - floor(x), fy = y - floor(y);
            const auto at = [&](I px, I py, U c) { return bit_cast<float>(t.data[(clamp(py, 0, I(t.height) - 1) * t.width + clamp(px, 0, I(t.width) - 1)) * 4 + c]); };
            U out[4];
            for (U c = 0; c < 4; c++)
                out[c] = ToHalf16(lerp(lerp(at(I(floor(x)), I(floor(y)), c), at(I(floor(x)) + 1, I(floor(y)), c), fx),
                    lerp(at(I(floor(x)), I(floor(y)) + 1, c), at(I(floor(x)) + 1, I(floor(y)) + 1, c), fx), fy));
            w.v.at(o.args[0].value)[l] = out[0] | out[1] << 16;
            auto& last = w.v.at(o.args[0].value + 1)[l];
            last = out[2] | (mask == 15 ? out[3] << 16 : last & 0xFFFF0000);
        });
    return nullptr;
}

function<void(Wave&, const Op&)> MoreOps(Op& op, bool gfx12)
{
    string& n = op.name;
    static const map<string, string> renamed{ { "s_add_co_u32", "s_add_u32" }, { "s_add_co_i32", "s_add_i32" }, { "s_sub_co_i32", "s_sub_i32" },
        { "s_sub_co_u32", "s_sub_u32" }, { "s_addk_co_i32", "s_addk_i32" }, { "s_and_not1_b32", "s_andn2_b32" }, { "s_barrier_wait", "s_barrier" } };
    if (const auto it = renamed.find(n); it != renamed.end()) n = it->second;
    if (n.starts_with("s_load_b") || n.starts_with("s_buffer_load_b") || n.starts_with("buffer_load_b") || n.starts_with("buffer_store_b"))
    {
        const auto at = n.rfind('b');
        const U dwords = U(stoul(n.substr(at + 1))) / 32;
        n = n.substr(0, at) + (dwords == 1 ? "dword" : "dwordx" + to_string(dwords));
    }
    n = Replaced(n, "ds_load_", "ds_read_");
    n = Replaced(n, "ds_store_2addr_", "ds_write2_");
    n = Replaced(n, "ds_store_", "ds_write_");
    // XeFG's textures: the descriptor's first word says which one (Texture)
    if (n == "image_load" || n == "image_store") return [gfx12, store = n == "image_store"](Wave& w, const Op& o)
        {
            const U mask = Mod(o, "dmask");
            if ((store && mask != 15) || o.mods.at("dim") != "SQ_RSRC_IMG_2D") Fail(o.text);
            auto& t = Textures.at(w.s[o.args.back().value]);
            for (U l = 0; l < Lanes; l++)
            {
                if (!(w.s[Exec] >> l & 1)) continue;
                // This LLVM leaves v0 as GFX12's second coordinate out
                const U x = Read(w, o.args[1], l), y = o.args.size() == 4 ? Read(w, o.args[2], l) : gfx12 && o.args[1].count == 1 ? w.v[0][l] : Read(w, o.args[1], l, 1);
                const bool in = x < t.width && y < t.height;
                if (store && !in) Fail("store outside the texture");
                if (o.mods.contains("d16"))
                {
                    // Two channels in a register, as halves
                    if (mask != 15 && mask != 7) Fail(o.text);
                    for (U c = 0; c < (mask == 15 ? 4u : 3u); c++)
                    {
                        auto& r = w.v.at(o.args[0].value + c / 2)[l];
                        const U s = c % 2 * 16, i = (y * t.width + x) * 4 + c;
                        if (store) t.data[i] = bit_cast<U>(FromHalf(r >> s & 0xFFFF));
                        else r = (r & ~(0xFFFFu << s)) | (in ? ToHalf16(bit_cast<float>(t.data[i])) : 0) << s;
                    }
                    continue;
                }
                for (U c = 0; c < 4; c++)
                    if (store) t.data[(y * t.width + x) * 4 + c] = w.v.at(o.args[0].value + c)[l];
                    else if (mask >> c & 1) w.v.at(o.args[0].value + popcount(mask & ((1u << c) - 1)))[l] = in ? t.data[(y * t.width + x) * 4 + c] : 0;
            }
        };
    if (n == "v_swap_b32") return [](Wave& w, const Op& o)
        {
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1) std::swap(w.v.at(o.args[0].value)[l], w.v.at(o.args[1].value)[l]);
        };
    // v_swap_b16, which this LLVM doesn't know: bit 7 of a register's number is its high half
    if (n == ".long")
        if (const U code = U(std::stoul(op.text.substr(op.text.find("0x")), nullptr, 16)); code >> 25 == 0x3F && (code >> 9 & 0xFF) == 0x66 && code >> 8 & 1)
            return [a = code >> 17 & 0xFF, b = code & 0xFF](Wave& w, const Op&)
                {
                    for (U l = 0; l < Lanes; l++)
                    {
                        if (!(w.s[Exec] >> l & 1)) continue;
                        U &x = w.v.at(a & 127)[l], &y = w.v.at(b & 127)[l];
                        const U sx = a >> 7 << 4, sy = b >> 7 << 4, hx = x >> sx & 0xFFFF, hy = y >> sy & 0xFFFF;
                        x = (x & ~(0xFFFFu << sx)) | hy << sx;
                        y = (y & ~(0xFFFFu << sy)) | hx << sy;
                    }
                };
    if (n == "s_getpc_b64") return [](Wave& w, const Op& o)
        {
            Scalar(w, o.args[0], U(VaCode) + o.address + 4);
            Scalar(w, o.args[0], U(VaCode >> 32) | 0xABCD0000, 1); // what is above the address isn't said
        };
    if (n == "s_barrier" && op.args.size()) op.args.clear();
    if (n == "s_delay_alu" || n.starts_with("s_wait_") || n == "s_sendmsg" || n == "s_barrier_signal") return [](Wave&, const Op&) {};

    const auto each = [](auto f) { return [f](Wave& w, const Op& o) { for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) f(w, o, l); }; };
    const auto dst = [](Wave& w, const Op& o, U l) -> U& { return w.v.at(o.args[0].value)[l]; };
    if (n == "v_wmma_i32_16x16x16_iu8") return [gfx12](Wave& w, const Op& o)
        {
            if (!o.mods.contains("neg_lo") || o.mods.at("neg_lo") != "[1,1,0]") Fail("signs of " + o.text);
            if (w.s[Exec] != ~0u) Fail("a multiply-add without all lanes");
            const U dwords = gfx12 ? 2 : 4;
            if (o.args[0].count != 8 || o.args[1].count != dwords || o.args[2].count != dwords) Fail("registers of " + o.text);
            const auto element = [&](const Operand& m, U line, U k) // A's row or B's column line
                {
                    const U lane = gfx12 ? k / 8 * 16 + line : line, at = gfx12 ? k % 8 : k;
                    const U x = w.v.at(m.value + at / 4)[lane];
                    // Both halves of a wave have the whole operand on GFX11
                    if (!gfx12 && x != w.v.at(m.value + at / 4)[lane + 16]) Fail("halves that differ in " + o.text);
                    return I(int8_t(x >> (8 * (at % 4))));
                };
            vector<Lane> out(8);
            for (U row = 0; row < 16; row++)
                for (U column = 0; column < 16; column++)
                {
                    const U lane = column + 16 * (gfx12 ? row / 8 : row % 2), r = gfx12 ? row % 8 : row / 2;
                    I sum = o.args[3].kind == Operand::Constant ? I(o.args[3].value) : I(w.v.at(o.args[3].value + r)[lane]);
                    for (U k = 0; k < 16; k++) sum += element(o.args[1], row, k) * element(o.args[2], column, k);
                    out[r][lane] = U(sum);
                }
            for (U r = 0; r < 8; r++) w.v.at(o.args[0].value + r) = out[r];
        };
    if (n == "v_permlanex16_b32") return [](Wave& w, const Op& o)
        {
            const Lane in = w.v.at(o.args[1].value);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                    w.v.at(o.args[0].value)[l] = in[(l / 16 ^ 1) * 16 + (Read(w, o.args[l % 16 < 8 ? 2 : 3], l) >> (4 * (l % 8)) & 15)];
        };
    if (n == "v_max_i32_dpp") return [](Wave& w, const Op& o)
        {
            if (o.mods.at("quad_perm") != "[1,0,3,2]" || w.s[Exec] != ~0u) Fail(o.text);
            const Lane a = w.v.at(o.args[1].value), b = w.v.at(o.args[2].value);
            for (U l = 0; l < Lanes; l++) w.v.at(o.args[0].value)[l] = U(max(I(a[l ^ 1]), I(b[l])));
        };
    if (n == "v_perm_b32") return each([=](Wave& w, const Op& o, U l)
        {
            const uint64_t from = uint64_t(Read(w, o.args[1], l)) << 32 | Read(w, o.args[2], l);
            const U select = Read(w, o.args[3], l);
            U x = 0;
            for (U i = 0; i < 4; i++)
            {
                const U s = select >> (8 * i) & 255;
                // 8 to 11: the sign of a 16-bit half. 12: 0, above it 255
                const U byte = s < 8 ? U(from >> (8 * s) & 255) : s < 12 ? (from >> (16 * (s - 8) + 15) & 1 ? 255 : 0) : s == 12 ? 0 : 255;
                x |= byte << (8 * i);
            }
            dst(w, o, l) = x;
        });
    if (n == "v_maxmin_i32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = U(min(max(I(Read(w, o.args[1], l)), I(Read(w, o.args[2], l))), I(Read(w, o.args[3], l)))); });
    if (n == "v_and_or_b32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = (Read(w, o.args[1], l) & Read(w, o.args[2], l)) | Read(w, o.args[3], l); });
    if (n == "v_bfe_i32") return each([=](Wave& w, const Op& o, U l)
        {
            const U at = Read(w, o.args[2], l) & 31, bits = Read(w, o.args[3], l) & 31;
            dst(w, o, l) = !bits ? 0 : U(I(Read(w, o.args[1], l) >> at << (32 - bits)) >> (32 - bits));
        });
    if (n == "v_mbcnt_lo_u32_b32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = U(popcount(Read(w, o.args[1], l) & ((1u << l) - 1))) + Read(w, o.args[2], l); });
    if (n == "v_fmac_f32_e32" || n == "v_dual_fmac_f32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = B(fma(Fl(Read(w, o.args[1], l)), Fl(Read(w, o.args[2], l)), Fl(dst(w, o, l)))); });
    if (n == "v_dual_cndmask_b32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = Read(w, o.args[w.s[Vcc] >> l & 1 ? 2 : 1], l); });
    n = Replaced(n, "v_dual_", "v_");
    if (n.starts_with("v_cmp")) n = Replaced(n, "_ne_i32", "_ne_u32");
    const auto scalar = [](auto f) { return [f](Wave& w, const Op& o) { Scalar(w, o.args[0], f(Read(w, o.args[1], 0), o.args.size() > 2 ? Read(w, o.args[2], 0) : 0)); }; };
    if (n == "s_sext_i32_i16") return scalar([](U a, U) { return U(I(int16_t(a))); });
    if (n == "s_pack_ll_b32_b16") return scalar([](U a, U b) { return (a & 0xFFFF) | b << 16; });
    if (n == "s_pack_hh_b32_b16") return scalar([](U a, U b) { return a >> 16 | (b & 0xFFFF0000); });
    if (n == "s_abs_i32") return [](Wave& w, const Op& o) { const U x = U(abs(I(Read(w, o.args[1], 0)))); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n == "s_max_i32") return [](Wave& w, const Op& o) { const I a = I(Read(w, o.args[1], 0)), b = I(Read(w, o.args[2], 0)); Scalar(w, o.args[0], U(max(a, b))); w.scc = a >= b; };
    if (n == "s_min_i32") return [](Wave& w, const Op& o) { const I a = I(Read(w, o.args[1], 0)), b = I(Read(w, o.args[2], 0)); Scalar(w, o.args[0], U(min(a, b))); w.scc = a < b; };
    if (n == "s_nor_b32") return [](Wave& w, const Op& o) { const U x = ~(Read(w, o.args[1], 0) | Read(w, o.args[2], 0)); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n == "s_and_saveexec_b32") return [](Wave& w, const Op& o)
        {
            const U old = w.s[Exec], x = Read(w, o.args[1], 0) & old;
            Scalar(w, o.args[0], old);
            w.s[Exec] = x, w.scc = x != 0;
        };
    if (n == "v_dot4_i32_iu8") return each([=](Wave& w, const Op& o, U l)
        {
            if (!o.mods.contains("neg_lo") || o.mods.at("neg_lo") != "[1,1,0]") Fail("signs of " + o.text);
            dst(w, o, l) = Dot(Read(w, o.args[1], l), Read(w, o.args[2], l)) + Read(w, o.args[3], l);
        });
    // A quad's lanes in another order as the first operand
    if (n == "v_add_nc_u32_dpp" || n == "v_add3_u32_e64_dpp") return [perm = op.mods.at("quad_perm"), three = n[5] == '3'](Wave& w, const Op& o)
        {
            const Lane first = w.v.at(o.args[1].value);
            auto& d = w.v.at(o.args[0].value);
            Lane out = d;
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1) out[l] = first[(l & ~3u) + (perm.at(1 + 2 * (l & 3)) - '0')] + Read(w, o.args[2], l) + (three ? Read(w, o.args[3], l) : 0);
            d = out;
        };
    if (n == "v_add_nc_u32_e64" && op.mods.contains("clamp")) return each([=](Wave& w, const Op& o, U l)
        { dst(w, o, l) = U(min<uint64_t>(uint64_t(Read(w, o.args[1], l)) + Read(w, o.args[2], l), ~0u)); });
    if (n == "ds_swizzle_b32") return [offset = Mod(op, "offset")](Wave& w, const Op& o)
        {
            // Its rotation of all lanes. Bit 10: to the higher ones
            if (offset >> 14 != 3 || (offset & 31)) Fail(o.text);
            const U n = offset >> 5 & 31;
            const Lane in = w.v.at(o.args[1].value);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1) w.v.at(o.args[0].value)[l] = in[(offset & 1024 ? l - n : l + n) & 31];
        };
    if (n == "v_cvt_f32_f16_e32") return each([=](Wave& w, const Op& o, U l)
        {
            const U r = o.args[1].value, h = w.v.at(r & 127)[l] >> (r & 128 ? 16 : 0) & 0xFFFF;
            if (o.args[1].kind != Operand::Vector || (h >> 10 & 31) == 31) Fail(o.text);
            const U e = h >> 10 & 31, m = h & 1023;
            const float f = e ? ldexp(float(m | 1024), int(e) - 25) : ldexp(float(m), -24);
            dst(w, o, l) = bit_cast<U>(h >> 15 ? -f : f);
        });
    if (n == "v_mov_b16_e32") return each([=, from = op.text.ends_with(".h"), to = op.text.find(".h,") != string::npos](Wave& w, const Op& o, U l)
        {
            const Operand& a = o.args[1];
            if (a.kind == Operand::Constant && a.value > 0xFFFF && a.value < 0xFFFF0000) Fail(o.text);
            const U x = (a.kind == Operand::Constant ? a.value : w.v.at(a.value & 127)[l] >> (from ? 16 : 0)) & 0xFFFF;
            U& d = w.v.at(o.args[0].value & 127)[l];
            d = to ? (d & 0xFFFF) | x << 16 : (d & 0xFFFF0000) | x;
        });
    if (n == "v_mul_hi_i32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = U(int64_t(I(Read(w, o.args[1], l))) * I(Read(w, o.args[2], l)) >> 32); });
    if (n == "v_max3_u32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = max({ Read(w, o.args[1], l), Read(w, o.args[2], l), Read(w, o.args[3], l) }); });
    if (n == "v_mad_u32_u24") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = (Read(w, o.args[1], l) & 0xFFFFFF) * (Read(w, o.args[2], l) & 0xFFFFFF) + Read(w, o.args[3], l); });
    if (n == "v_maxmin_f32" || n == "v_maxmin_num_f32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = B(fmin(fmax(Fl(Read(w, o.args[1], l)), Fl(Read(w, o.args[2], l))), Fl(Read(w, o.args[3], l)))); });
    if (n == "s_bfm_b32") return scalar([](U a, U b) { return ((1u << (a & 31)) - 1) << (b & 31); });
    if (n == "s_mul_f32") return scalar([](U a, U b) { return B(Fl(a) * Fl(b)); });
    if (n == "v_s_rcp_f32") return scalar([](U a, U) { return B(1.0f / Fl(a)); });
    if (n == "s_cvt_f32_u32") return scalar([](U a, U) { return B(float(a)); });
    if (n == "s_cvt_u32_f32") return scalar([](U a, U) { return ToInt<U>(a); });
    if (n == "s_cmpk_gt_u32") return [](Wave& w, const Op& o) { w.scc = Read(w, o.args[0], 0) > (Read(w, o.args[1], 0) & 0xFFFF); };
    if (n == "s_add_f32") return scalar([](U a, U b) { return B(Fl(a) + Fl(b)); });
    if (n == "s_sub_f32") return scalar([](U a, U b) { return B(Fl(a) - Fl(b)); });
    if (n == "v_s_exp_f32") return scalar([](U a, U) { return B(exp2(Fl(a))); });
    if (n == "s_cvt_f32_i32") return scalar([](U a, U) { return B(float(I(a))); });
    if (n == "s_ashr_i32") return [](Wave& w, const Op& o) { const U x = U(I(Read(w, o.args[1], 0)) >> (Read(w, o.args[2], 0) & 31)); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n == "s_bfe_i32") return [](Wave& w, const Op& o)
        {
            const U at = Read(w, o.args[2], 0) & 31, bits = Read(w, o.args[2], 0) >> 16 & 127;
            if (bits + at > 32 || !bits) Fail(o.text);
            const U x = U(I(Read(w, o.args[1], 0) << (32 - at - bits)) >> (32 - bits));
            Scalar(w, o.args[0], x), w.scc = x != 0;
        };
    if (n == "s_lshl_b64" || n == "s_add_nc_u64") return [add = n == "s_add_nc_u64"](Wave& w, const Op& o)
        {
            const auto wide = [&](U i) { return uint64_t(Read(w, o.args[i], 0, 1)) << 32 | Read(w, o.args[i], 0); };
            const uint64_t x = add ? wide(1) + wide(2) : wide(1) << (Read(w, o.args[2], 0) & 63);
            Scalar(w, o.args[0], U(x)), Scalar(w, o.args[0], U(x >> 32), 1);
            if (!add) w.scc = x != 0;
        };
    return FloatOps(op, gfx12);
}

// What comes out times 2 or 4, or halved: of floats alone, whose result is rounded before
function<void(Wave&, const Op&)> Scaled(Op& op, function<void(Wave&, const Op&)> run)
{
    if (!op.mods.contains("mul") && !op.mods.contains("div")) return run;
    const float by = op.mods.contains("mul") ? stof(op.mods.at("mul")) : 1.0f / stof(op.mods.at("div"));
    if (op.name.starts_with("v_s_") && op.name.ends_with("_f32") && op.args.at(0).kind == Operand::Scalar && !op.mods.contains("clamp"))
        return [run, by](Wave& w, const Op& o) { run(w, o); Scalar(w, o.args[0], B(Fl(Read(w, o.args[0], 0)) * by)); };
    if (op.name.find("_f32") == string::npos || op.name.starts_with("v_cmp") || op.args.at(0).kind != Operand::Vector || op.mods.contains("clamp")) Fail(op.text);
    return [run, by](Wave& w, const Op& o)
        {
            run(w, o);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1) w.v.at(o.args[0].value)[l] = B(Fl(w.v[o.args[0].value][l]) * by);
        };
}

vector<Op> DecodeMatrix(const vector<unsigned char>& object)
{
    const string file = "/tmp/aco_unet_test_" + to_string(getpid()) + ".elf";
    FILE* f = fopen(file.c_str(), "wb");
    if (!f || fwrite(object.data(), 1, object.size(), f) != object.size() || fclose(f)) Fail("writing " + file);
    const auto lines = Disassemble(file);
    remove(file.c_str());
    vector<Op> ops;
    const auto parse = [](const string& text, U address)
        {
            Op op;
            op.text = text, op.address = address;
            const auto space = text.find(' ');
            op.name = text.substr(0, space);
            string rest = space == string::npos ? "" : text.substr(space + 1);
            // The high half of v4 in an instruction of 16-bit registers, which this LLVM takes for v132
            for (size_t at; (at = rest.find("/*Invalid register")) != string::npos;) rest.erase(at, rest.find("*/", at) + 2 - at);
            const auto& n = op.name;
            if (n.starts_with("s_wait") || n == "s_delay_alu" || n == "s_clause" || n == "s_nop" || n == "s_sendmsg") return op;
            while (!rest.empty())
            {
                const auto comma = rest.find(", ");
                string part = rest.substr(0, comma);
                rest = comma == string::npos ? "" : rest.substr(comma + 2);
                const auto end = part.find(' ');
                string mods = end == string::npos ? "" : part.substr(end + 1);
                string operand = part.substr(0, end);
                if (n.starts_with("image_") && operand.starts_with("[")) operand.erase(0, 1); // the coordinates' registers
                if (n.starts_with("image_") && operand.ends_with("]") && operand.find('[') == string::npos) operand.pop_back();
                bool minus = false;
                if (operand.starts_with("neg(")) minus = true, operand = operand.substr(4, operand.size() - 5);
                op.args.push_back(operand == "off" ? Operand{} : operand.starts_with("ttmp") ? Operand{ Operand::Scalar, Ttmp0 + U(stoul(operand.substr(4))) } :
                    operand == "src_scc" ? Operand{ Operand::Scalar, Scc } : Parse(operand, text));
                if (minus) op.args.back().neg = true;
                while (!mods.empty())
                {
                    const auto next = mods.find(' ');
                    const string m = mods.substr(0, next);
                    mods = next == string::npos ? "" : mods.substr(next + 1);
                    static const vector<string> known{ "offset", "offset0", "offset1", "offen", "op_sel", "neg_lo", "quad_perm", "row_mask", "bank_mask", "bound_ctrl", "fi", "op_sel_hi", "dmask", "dim", "r128", "a16", "unorm", "gds", "clamp", "d16", "neg_hi", "mul", "div",
                        "dst_sel", "dst_unused", "src0_sel", "src1_sel" }; // RDNA 2 alone has these
                    const auto colon = m.find(':');
                    if (m.empty()) continue;
                    if (ranges::find(known, m.substr(0, colon)) == known.end()) Fail("modifier " + m + " of " + text);
                    op.mods[m.substr(0, colon)] = colon == string::npos ? "1" : m.substr(colon + 1);
                }
            }
            return op;
        };
    vector<pair<Op, Op>> pairs;
    for (const auto& l : lines)
        if (const auto two = l.text.find(" :: "); two != string::npos)
        {
            pairs.push_back({ parse(l.text.substr(0, two), l.address), parse(l.text.substr(two + 4), l.address) });
            ops.push_back({ "dual", l.text, {}, {}, l.address, {} });
        }
        else
            ops.push_back(parse(l.text, l.address));
    size_t next = 0;
    for (auto& op : ops)
    {
        if (op.name == "dual")
        {
            // Both read before either writes
            auto [x, y] = pairs[next++];
            x.run = Compile(x), y.run = Compile(y);
            op.run = [x, y](Wave& w, const Op&)
                {
                    auto& second = w.v.at(y.args[0].value);
                    const Lane before = second;
                    y.run(w, y);
                    const Lane after = exchange(second, before);
                    x.run(w, x);
                    second = after;
                };
            continue;
        }
        if (op.name == "s_branch" || op.name.starts_with("s_cbranch"))
        {
            const U to = op.address + 4 + U(I(int16_t(op.args.at(0).value)) * 4);
            for (size_t i = 0; i < ops.size(); i++)
                if (ops[i].address == to) op.target = int(i);
            if (op.target < 0) Fail("target of " + op.text);
        }
        op.run = Scaled(op, Compile(op));
        if (op.text.find("src_scc") != string::npos)
            op.run = [run = op.run](Wave& w, const Op& o) { w.s[Scc] = w.scc; run(w, o); };
    }
    return ops;
}
