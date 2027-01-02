// SPDX-License-Identifier: GPL-3.0-or-later
//
// The kernels of src/MfgPort/Aco/aco_unet.bin on emulator.h, each step of the U-Net as AcoUNetPolicy.h picks and dispatches it, for all ten chips: every byte
// that it writes against the same layer in plain sums, and nothing written beside it. The whole ELF runs, from the registers that its metadata names: the tables
// with XeFG's descriptors, and the root constants in memory with the buffers' descriptors.
// And what AcoUNetPolicy.h does with a file or a picture that is wrong.
//
// C++23, clang's llvm-objdump. usage: aco_unet_test <aco_unet.bin> [machine: 65 70 71 68 67 74 85 88 72 78, all without it, 0 for the policy alone]
#include "emulator.h"
#include "../../src/MfgPort/Aco/AcoUNetPolicy.h"
#include "../../src/MfgPort/OpticalD3d12Policy.h"

#include <fstream>
#include <iterator>
#include <utility>

namespace aco = xefg_aco;

namespace
{
vector<uint8_t> file;
aco::Pack pack;

struct Buffers { ::Memory memory; mt19937 random; };
constexpr uint64_t VaIn = 0x8001'2340'0000, VaWeights = 0x12'fff0'0000, VaParams = 0x7ff'0001'0000, VaOut = 0x9'8765'0000, VaSkip = 0x4'0000'0000,
	VaSpill = 0x2345'9234'0000, VaTables = 0x2345'8000'1000;

vector<U>& Add(Buffers& b, uint64_t va, U bytes, bool zero = false)
{
	b.memory.buffers.push_back({ va, vector<U>(bytes / 4) });
	if (!zero)
		for (auto& x : b.memory.buffers.back().data)
			x = b.random();
	return b.memory.buffers.back().data;
}

uint64_t compared = 0, varied = 0;
U runs = 0;
map<pair<aco::Kernel, U>, bool> ran;
U tables[aco::kComposeTables]; // the low halves of the descriptor tables' addresses

// A card of each chip: RDNA 3, 3.5 and 4
constexpr U kCards[]{ 0x744c, 0x747e, 0x7480, 0x15bf, 0x150e, 0x1586, 0x1114, 0x1902, 0x7590, 0x7550 };

// The machine that its code is taken apart as: LLVM 18 doesn't know gfx1152 and gfx1153 yet, whose instructions are gfx1150's
uint8_t Known(const aco::Chip& chip) { return chip.machine == 0x55 || chip.machine == 0x58 ? 0x43 : chip.machine; }

struct View { U words[8]; };
// With the size where GFX11 and 12 have it, and the first level 0. The first word says which texture it is
View TextureView(U index)
{
	const U w = Textures[index].width - 1, h = Textures[index].height - 1;
	return { { index, 1 | w << 30, w >> 2 | h << 14, 0, 0xBAD10004, 0xBAD10005, 0xBAD10006, 0xBAD10007 } };
}

void Run(const aco::Chip& chip, const aco::Pass& pass, Buffers& b, const vector<pair<U, View>>& views, const string& what)
{
	static map<pair<aco::Kernel, U>, Program> programs;
	if (!pass.Valid()) Fail("the pass of " + what);
	auto& program = programs[{ pass.kernel, chip.machine }];
	if (program.ops.empty())
	{
		const auto object = pack.Find(pass.kernel, chip.machine);
		if (object.elf.empty()) Fail("no object for " + what);
		vector<unsigned char> bytes(object.elf.begin(), object.elf.end());
		bytes[aco::Pack::kMachineAt] = Known(chip);
		const string text(bytes.begin(), bytes.end());
		const auto field = [&](const string& name) {
			const auto* p = bytes.data() + text.find(name) + name.size();
			return *p < 128 ? U(*p) : *p == 0xCC ? U(p[1]) : *p == 0xCD ? U(p[1]) << 8 | p[2] : (Fail("metadata"), 0u);
		};
		program = { DecodeMatrix(bytes), object.threads, field(".vgpr_count"), field(".lds_size") };
	}
	ran[{ pass.kernel, chip.machine }] = true;
	// The driver's: 16 bytes of its own, then the constants. What the pass doesn't set isn't known
	const size_t spilled = b.memory.buffers.size();
	auto& spill = Add(b, VaSpill, 4096);
	copy_n(pass.words, pass.used, spill.begin() + 4);
	for (auto& t : tables) t = b.random();
	for (const auto& [slot, view] : views)
	{
		const uint64_t va = VaTables + slot * 0x100000ull;
		copy_n(view.words, 8, Add(b, va, 64).data());
		tables[slot - 1] = U(va);
	}
	// After the constants, there are the tables again. Those that aren't in registers come from here
	copy(begin(tables), end(tables), b.memory.buffers[spilled].data.begin() + 4 + 48);
	for (U z = 0; z < pass.z; z++)
		for (U y = 0; y < pass.y; y++)
			for (U x = 0; x < pass.x; x++)
			{
				GroupZ = z;
				Group(program, b.memory, x, y, b.random);
			}
}

// The mod's tensors: zeros around the picture (MfgUNetChainRuntime.h, AllocateTensorUnlocked)
aco::Tensor Sized(uint64_t va, U w, U h, U channels)
{
	const U padded = (w + 15) / 16 * 16 + 18, rows = h + 4;
	return { { va, channels / 16 * rows * padded * 16ull + 65536 }, w, h, channels, padded, rows };
}
U At(const aco::Tensor& t, U x, U y, U c) { return ((c / 16 * t.rows + y) * t.padded + x) * 4 + c % 16 / 4; } // x and y with the zeros
vector<U>& AddTensor(Buffers& b, const aco::Tensor& t, bool positive = false)
{
	auto& d = Add(b, t.memory.va, U(t.memory.bytes), true);
	for (U cb = 0; cb < t.channels / 16; cb++)
		for (U y = 1; y <= t.height; y++)
			for (U x = 1; x <= t.width; x++)
				for (U k = 0; k < 4; k++) d[((cb * t.rows + y) * t.padded + x) * 4 + k] = b.random() & (positive ? 0x7F7F7F7F : ~0u);
	return d;
}
void Put(vector<U>& expected, U dword, U k, U b)
{
	auto& e = expected[dword];
	e = (e & ~(0xFFu << (8 * k))) | (b & 0xFF) << (8 * k);
	b &= 0xFF, compared++, varied += b != 0 && b != 127 && b != 0x80;
}

// full: the U-Net's input width, by which the kernels are picked. wider: the encoder's tensors are larger than what the decoder makes of them, as XeFG's are,
// whose width is a multiple of 256 and whose height is one of 32
void Step(const aco::Chip& chip, U step, U full, U outW, U outH, bool wider, bool sweep = false)
{
	const string what = string(chip.name) + " step " + to_string(step) + " of " + to_string(full) + ", " + to_string(outW) + "x" + to_string(outH) + (wider ? ", wider input" : "") + (sweep ? ", row by row" : "");
	::Shape s = Layers[step];
	const bool pool = step < 4, up = step == 5 || step == 7 || step == 9, first = step == 0, last = step == aco::kLastStep;
	if (up) s.kind = 'u';
	Buffers b{ {}, mt19937(step * 100 + outW) };
	b.memory.buffers.reserve(12);
	const U more = wider && (up || last) ? 5 : 0;
	const U inW = pool ? 2 * outW - (outW & 1) : up || last ? (outW + 1) / 2 + (up ? more : 0) : outW, inH = pool ? 2 * outH - (outH & 1) : up || last ? (outH + 1) / 2 + (up ? more : 0) : outH;
	const auto in = Sized(VaIn, inW, inH, s.in), skip = Sized(VaSkip, outW + 2 * more, outH + 2 * more, s.in), out = Sized(VaOut, outW, outH, s.out);
	// What the steps that enlarge read is what 4, 6, 8 and 10 wrote: all but the first of them have negative values
	auto &input = AddTensor(b, in, step == 5), &skips = AddTensor(b, skip, true), &weights = Add(b, VaWeights, s.out * s.in * 9), &params = Add(b, VaParams, s.out * 8),
		&output = Add(b, VaOut, U(out.memory.bytes));
	uniform_real_distribution<float> scale(0.5f, 1.5f), bias(-20.0f, 60.0f);
	for (U i = 0; i < s.out; i++)
	{
		params[i] = bit_cast<U>(scale(b.random) * 60.0f / (5461.0f * sqrt(float(s.in * 9))));
		params[s.out + i] = bit_cast<U>(bias(b.random));
	}
	Textures.clear();
	auto plain = input; // what the step reads, as a tensor: the first one's texture with 0x80 added, also outside
	if (first)
	{
		Textures.push_back({ inW, inH, vector<U>(inW * inH * 4) });
		for (auto& x : Textures[0].data) x = b.random();
		for (auto& x : plain) x = 0x80808080;
		for (U y = 0; y < inH; y++) for (U x = 0; x < inW; x++) for (U k = 0; k < 4; k++)
			plain[((y + 1) * in.padded + x + 1) * 4 + k] = Textures[0].data[(y * inW + x) * 4 + k] + 0x80808080u;
	}
	if (last)
	{
		const U w = skip.width, h = skip.height;
		Textures = { { w, h, vector<U>(w * h * 4) }, { outW, outH, vector<U>(outW * outH * 4, 0x12345678) } };
		for (U y = 0; y < h; y++) for (U x = 0; x < w; x++) for (U k = 0; k < 4; k++)
			Textures[0].data[(y * w + x) * 4 + k] = skips[((y + 1) * skip.padded + x + 1) * 4 + k];
	}
	const aco::Memory w{ VaWeights, weights.size() * 4 }, p{ VaParams, params.size() * 4 };
	const auto pass = last ? aco::LastPass(chip, full, outW, outH, in, w, p) : aco::StepPass(chip, step, full, inH, first ? nullptr : &in, up ? &skip : nullptr, out, w, p, sweep);
	auto expected = last ? vector<U>(outW * outH * 4) : output;
	const auto source = input;
	Run(chip, pass, b, first ? vector<pair<U, View>>{ { 1, TextureView(0) } } : last ? vector<pair<U, View>>{ { 1, TextureView(0) }, { 4, TextureView(1) } } : vector<pair<U, View>>{}, what);
	const U convW = pool ? 2 * outW : outW, convH = pool ? 2 * outH : outH;
	const ::Tensor rin{ in.width, in.height, in.padded, in.rows, U(in.memory.bytes) }, rout{ outW, outH, out.padded, out.rows, 0 },
		rskip{ skip.width, skip.height, skip.padded, skip.rows, U(skip.memory.bytes) };
	Reference r{ s, rin, rout, rskip, plain, weights, params, skips, convW, convH, {} };
	if (s.kind == 'u') r.Upsample();
	for (U oc = 0; oc < s.out; oc++)
		for (U y = 0; y < outH; y++)
			for (U x = 0; x < outW; x++)
				Put(expected, last ? (y * outW + x) * 4 + oc / 4 : At(out, x + 1, y + 1, oc), oc % 4, r.Output(x, y, oc));
	if (input != source) Fail("the input of " + what);
	const auto& made = last ? Textures[1].data : output;
	U different = 0;
	for (size_t i = 0; i < made.size(); i++) different += made[i] != expected[i];
	if (different) Fail(what + ": " + to_string(different) + " words differ");
	runs++;
}

void Expect(bool ok, const char* what) { if (!ok) Fail(what); }

// ---- The policy ------------------------------------------------------------------------------------------------------------------------------

void Policy()
{
	using aco::ChipOf;
	Expect(ChipOf(0x1002, 0x7550).machine == 0x4e && ChipOf(0x1002, 0x7590).machine == 0x48 && ChipOf(0x1002, 0x744c).machine == 0x41 && ChipOf(0x1002, 0x747e).machine == 0x46 &&
		ChipOf(0x1002, 0x7480).machine == 0x47 && ChipOf(0x1002, 0x15bf).machine == 0x44, "the chips");
	Expect(ChipOf(0x1002, 0x150e).machine == 0x43 && ChipOf(0x1002, 0x1586).machine == 0x4a && ChipOf(0x1002, 0x1114).machine == 0x55 && ChipOf(0x1002, 0x1902).machine == 0x58, "RDNA 3.5's");
	for (const auto& [pci, machine] : { pair<U, U>{ 0x744b, 0x41 }, { 0x73f0, 0x47 }, { 0x7487, 0x47 }, { 0x748b, 0x47 }, { 0x749f, 0x47 }, { 0x1900, 0x44 }, { 0x1901, 0x44 } })
		Expect(ChipOf(0x1002, pci).machine == machine, "a card that is rare");
	Expect(!ChipOf(0x1002, 0x73df) && !ChipOf(0x10de, 0x7550) && !ChipOf(0x1002, 0x73ff) && !ChipOf(0x1002, 0x164e) && !ChipOf(0x1002, 0x74a1) && !ChipOf(0x10de, 0x150e) && !ChipOf(0, 0),
		"cards that have no kernels");
	for (const U pci : kCards) // a driver is only offered another machine whose instructions are the same
		for (const U other : aco::AlsoTakenAs(ChipOf(0x1002, pci).machine))
		{
			const auto chip = ChipOf(0x1002, pci);
			const auto line = [](U machine) { return machine == 0x48 || machine == 0x4e ? 12 : machine == 0x43 || machine == 0x4a || machine == 0x55 || machine == 0x58 ? 115 : 11; };
			Expect(other == 0 || (other != chip.machine && line(other) == line(chip.machine)), "what else a driver may take it as");
		}

	// A file that isn't whole, or isn't one
	const auto opens = [](vector<uint8_t> f) { return aco::Pack{}.Open(f); };
	Expect(opens(file), "the file opens");
	for (const size_t cut : { size_t(0), size_t(7), size_t(47), size_t(60), size_t(4096), file.size() - 64 })
		Expect(!opens({ file.begin(), file.begin() + cut }), "a file that is cut off");
	for (const size_t at : { size_t(0), size_t(8), size_t(48), size_t(55), size_t(59) })
	{
		auto f = file;
		f[at] = 0xFF;
		Expect(!opens(f), "a file with a wrong head");
	}
	for (const U pci : kCards)
		Expect(pack.Complete(ChipOf(0x1002, pci)), "a kernel for every step");
	Expect(!pack.Complete({}), "no card");

	// A pass that can't run
	const auto chip = ChipOf(0x1002, 0x7550);
	const auto t = Sized(0x1000, 64, 32, 16);
	const aco::Memory m{ 0x2000, 64 };
	Expect(aco::StepPass(chip, 10, 1280, 736, &t, nullptr, t, m, m).Valid(), "a step's pass");
	Expect(!aco::StepPass(chip, 10, 1280, 736, nullptr, nullptr, t, m, m).Valid() && !aco::StepPass(chip, 9, 1280, 736, &t, nullptr, t, m, m).Valid() &&
		!aco::StepPass(chip, 11, 1280, 736, &t, nullptr, t, m, m).Valid(), "a step without what it needs");
	Expect(!aco::StepPass(chip, 10, 1280, 736, &t, nullptr, t, {}, m).Valid() && !aco::StepPass(chip, 10, 1280, 736, &t, nullptr, t, { 0x2002, 64 }, m).Valid(), "a buffer that isn't there");

	// What is compared. A tensor of 40x20 with 32 channels, and a picture without zeros around
	mt19937 random(5);
	for (const bool picture : { false, true })
	{
		const auto tensor = Sized(0, 40, 20, 32);
		const aco::Shape s = picture ? aco::ShapeOfPicture(40, 20) : aco::ShapeOf(tensor);
		vector<uint8_t> a(size_t(s.Lines() * s.LineBytes()));
		const auto each = [&](auto f) {
			for (U b = 0; b < s.blocks; b++) for (U y = 0; y < s.height; y++) for (U x = 0; x < s.width; x++) for (U c = 0; c < 16; c++)
				f(size_t(((b * s.rows + y + s.halo) * s.padded + x + s.halo) * 16 + c));
		};
		each([&](size_t i) { a[i] = uint8_t(random()); });
		const aco::Window all{ 0, s.Lines(), 0, a.size() };
		auto b = a;
		auto f = aco::Compare(a.data(), b.data(), s, all);
		Expect(f.Fine() && f.bytes == U(s.blocks) * 40 * 20 * 16 && f.varied > f.pixels * 9 / 10, "the same bytes");
		const size_t one = size_t((s.halo * s.padded + s.halo + 3) * 16 + 5);
		b[one] = uint8_t(a[one] + 1);
		f = aco::Compare(a.data(), b.data(), s, all);
		Expect((f.close == 1 || a[one] == 127) && f.x == 3 && f.y == 0 && f.channel == 5, "where the first one is");
		b[one] = uint8_t(a[one] ^ 0x40);
		Expect(!aco::Compare(a.data(), b.data(), s, all).Fine(), "one wrong byte");
		b = a;
		U n = 0;
		each([&](size_t i) { if (a[i] < 127 && ++n % 64 == 0) b[i]++; });
		Expect(!aco::Compare(a.data(), b.data(), s, all).Fine(), "too many that are 1 apart");
		each([&](size_t i) { b[i] = aco::kUnwritten; });
		Expect(aco::Compare(a.data(), b.data(), s, all).missing == f.pixels, "nothing written");
		if (!picture)
		{
			b = a;
			b[3] = 1;
			f = aco::Compare(a.data(), b.data(), s, all);
			Expect(f.outside == 1 && !f.Fine(), "a byte beside the picture");
		}
	}

	// Which piece is next: all of each step once, then some at random
	const auto shape = [](U step) { return step == aco::kLastStep ? aco::ShapeOfPicture(1280, 720) : aco::ShapeOf(Sized(0, 640 >> step / 2, 368 >> step / 2, 16u << step / 2)); };
	aco::Found good{};
	good.pixels = 100, good.varied = 50, good.bytes = 1600;
	aco::Found empty = good, bad = good;
	empty.varied = 0, bad.wrong = 1;
	aco::Check check;
	check.Begin(0, aco::kLastStep);
	vector<uint64_t> seen(aco::kSteps);
	U pieces = 0;
	while (!check.Passed())
	{
		Expect(check.Due(false) && ++pieces < 1000, "a piece is due");
		const auto s = shape(check.Step());
		const auto w = check.Next(s);
		Expect(w.bytes <= aco::Check::kPiece && w.bytes && w.offset + w.bytes <= s.Lines() * s.LineBytes(), "a piece is inside");
		seen[check.Step()] += w.bytes;
		Expect(check.Read(good, s, w) == aco::Check::Answer::Fine, "a right piece");
	}
	for (U step = 0; step < aco::kSteps; step++) Expect(seen[step] == shape(step).Lines() * shape(step).LineBytes(), "every byte once");
	Expect(!check.Due(false), "nothing more while the ordinary kernels run");
	U pictures = 0, watched = 0;
	for (; watched < 100; pictures++)
		if (check.Due(true))
		{
			const auto s = shape(check.Step());
			const auto w = check.Next(s);
			Expect(w.bytes && w.offset + w.bytes <= s.Lines() * s.LineBytes(), "a piece at random is inside");
			check.Read(good, s, w), watched++;
		}
	Expect(pictures == 64 * 48 + 36 * 256, "how often");
	while (!check.Due(true)) {}
	const U step = check.Step();
	const auto w = check.Next(shape(step));
	Expect(check.Read(bad, shape(step), w) == aco::Check::Answer::Again && check.Due(true) && check.Step() == step && check.Next(shape(step)).line == w.line, "once more, the same piece");
	Expect(check.Read(bad, shape(step), w) == aco::Check::Answer::Wrong, "twice wrong");

	check.Begin(1, 10);
	Expect(check.Step() == 1 && check.Of() == 10, "at a part of the size");
	Expect(check.Due(false) && check.Read(bad, shape(1), check.Next(shape(1))) == aco::Check::Answer::Again, "a wrong piece");
	Expect(check.Read(good, shape(1), check.Next(shape(1))) == aco::Check::Answer::Fine, "that was right the second time");
	check.Begin(4, 4);
	const auto s4 = shape(4);
	while (check.Read(empty, s4, check.Next(s4)) == aco::Check::Answer::Fine && !check.Due(false)) break;
	Expect(!check.Passed(), "an empty picture doesn't count");
}

#include "compose.h"
} // namespace

int main(int argc, char** argv)
{
	if (argc < 2) Fail("usage: aco_unet_test <aco_unet.bin> [machine]");
	ifstream f(argv[1], ios::binary);
	file.assign(istreambuf_iterator<char>(f), {});
	if (!pack.Open(file)) Fail("can't open the pack");
	Policy();
	ComposePolicy();
	printf("The policy: fine\n");
	for (const U pci : kCards)
	{
		const auto chip = aco::ChipOf(0x1002, pci);
		const bool gfx12 = chip.family == aco::Family::Rdna4;
		if (argc > 2 && U(atoi(argv[2])) != chip.machine) continue;
		Cpu = Known(chip) == chip.machine ? chip.name : "gfx1150";
		LastWord = chip.Format();
		More = [=](Op& op) { return MoreOps(op, gfx12); };
		// GFX12 has the group's and the wave's numbers in registers of the system's, GFX11 after the 16 that the metadata names
		Start = [=](Wave& w, U wave, U gx, U gy) {
			copy_n(tables, 4, w.s + 2);
			w.s[6] = U(VaSpill);
			if (!gfx12)
			{
				w.s[18] = GroupZ;
				w.s[19] = 0x80000000 | wave << 20;
				return;
			}
			for (U i = 16; i < 20; i++) w.s[i] = 0xDEAD0000 + i;
			w.s[Ttmp0 + 9] = gx, w.s[Ttmp0 + 7] = gy | GroupZ << 16, w.s[Ttmp0 + 8] = wave << 25;
		};
		for (const U full : { 1280u, 1920u })
			for (U step = 0; step < aco::kSteps; step++)
			{
				if (full == 1920u && aco::KernelOf(chip.family, step, 1280u) == aco::KernelOf(chip.family, step, 1920u)) continue;
				for (const auto& [w, h] : { pair<U, U>{ 37, 11 }, { 64, 16 }, { 5, 3 }, { 100, 50 } }) Step(chip, step, full, w, h, false);
				Step(chip, step, full, 53, 21, true);
				if (full == 1280u && aco::SweepOf(step) != aco::Kernel::Count) // also pictures that end in the middle of a wave's rows
					for (const auto& [w, h] : { pair<U, U>{ 37, 11 }, { 64, 32 }, { 5, 3 }, { 100, 50 }, { 17, 65 } }) Step(chip, step, full, w, h, false, true);
			}
		// How the camera turned: src/CurvedFrames.h, TurnWord
		constexpr U kTurn = 30u | (1024u - 45u) << 10 | 2u << 20 | 24u << 26;
		if (!pack.Find(aco::Kernel::TailCompose, chip.machine).elf.empty())
			for (const Variant& v : { Variant{ false, false, 0 }, { true, false, 0 }, { true, true, 0 }, { true, true, kTurn } })
				Compose(chip, 128, 64, v), Compose(chip, 75, 43, v);
		for (U k = 0; k < aco::kKernels; k++)
			if (!pack.Find(aco::Kernel(k), chip.machine).elf.empty() && !ran[{ aco::Kernel(k), chip.machine }]) Fail("a kernel that nothing ran: " + to_string(k));
		printf("%s: every step writes the same bytes as the plain sums\n", chip.name), fflush(stdout);
	}
	if (colors) printf("Step 11 and the composition in one: %llu colors, the furthest %.2f of 1023 off, %.3f on average, %llu cells without a near vector, %llu pixels moved by the turn\n",
		(unsigned long long)colors, furthest * 1023, off_total / colors * 1023, (unsigned long long)holes, (unsigned long long)turns);
	if (runs) printf("PASS %u steps, %llu bytes, %.0f%% of them not clamped\n", runs, (unsigned long long)compared, 100.0 * varied / compared);
}
