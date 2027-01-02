// SPDX-License-Identifier: GPL-3.0-or-later
//
// The kernels of src/MfgPort/Aco/aco_rdna2.bin on emulator.h: every byte that each of them writes against the same layer in plain sums, and nothing written beside
// it. The whole ELF runs, from the registers that its metadata names, with the root constants in memory as AMD's driver puts them there. The layers in plain sums are
// Valarck's check_unet.cpp's and check_flow_bytes.cpp's (GPL-3.0). What an emulator can't show is the driver's import, the waits and the speed.
//
// C++23, clang's llvm-objdump. usage: aco_rdna2_test <aco_rdna2.bin> [kernel's name]
#include "emulator.h"
#include "../../src/MfgPort/Aco/AcoRdna2Policy.h"
#include "../../src/MfgPort/NetworkPortPolicy.h"

#include <fstream>
#include <iterator>

namespace aco = xefg_aco;

namespace
{
aco::Pack pack;
constexpr uint64_t VaA = 0x8001'2340'0000, VaB = 0x12'fff0'0000, VaC = 0x7ff'0001'0000, VaD = 0x9'8765'0000, VaE = 0x4'0000'0000, VaSpill = 0x2345'9234'0000;
uint64_t compared = 0, varied = 0;
U runs = 0;

struct Bench
{
	::Memory memory;
	mt19937 random;
	explicit Bench(U seed) : random(seed) { memory.buffers.reserve(8); }
	vector<U>& Add(uint64_t va, size_t bytes)
	{
		memory.buffers.push_back({ va, vector<U>(bytes / 4) });
		for (auto& x : memory.buffers.back().data) x = random();
		return memory.buffers.back().data;
	}
};

// LLVM doesn't take three things apart that the hardware has and ACO uses: a load into s[92:107], the last scalar registers and vcc, a descriptor in s[104:107],
// and a third operand of an instruction that has two. The first two are shown to it with s[0:15] or s[0:3] and get their registers back, the third without that
// operand. After Valarck's Decode()
vector<Op> Decoded(vector<unsigned char> bytes)
{
	constexpr size_t kText = 256u; // the builder's .p2align 8
	if (const U first = 0xBE8C0306; memcmp(&bytes.at(kText), &first, 4) != 0) Fail("where the code begins");
	const string file = "/tmp/aco_rdna2_test_" + to_string(getpid()) + ".elf";
	map<U, U> loads;
	vector<U> buffers, bases;
	for (bool again = true; again;)
	{
		FILE* f = fopen(file.c_str(), "wb");
		if (!f || fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size() || fclose(f)) Fail("writing " + file);
		again = false;
		for (const auto& l : Disassemble(file))
		{
			// Behind one that it doesn't know LLVM may be out of step, so that only what is surely one of these is put right in the same pass
			if (!l.text.starts_with(".long")) continue;
			auto* const at = &bytes.at(kText + l.address);
			U words[2];
			memcpy(words, at, 8);
			if (const U high = words[0] >> 16; high == 0xD56A || high == 0xD719 || high == 0xD569 || high == 0xD700)
			{
				if ((words[1] >> 18 & 511) != 128) Fail("a third operand");
				words[1] &= ~(511u << 18);
			}
			else if (words[0] >> 26 == 0x38 && (words[1] >> 16 & 31) == 26u) // a descriptor in s104 to s107, where vcc is the last two
			{
				buffers.push_back(l.address);
				words[1] &= ~(31u << 16);
			}
			else if (words[0] >> 24 == 0xF4 && (words[0] & 63) == 52u)
			{
				bases.push_back(l.address);
				words[0] &= ~63u;
			}
			else
			{
				if ((words[0] & 0xFFFFFFC0u & ~(127u << 6)) != 0xF4300000u || (words[0] >> 6 & 127) + 15 > Vcc + 1)
				{
					if (again) continue;
					Fail("unknown instruction " + l.text);
				}
				loads[l.address] = words[0] >> 6 & 127;
				words[0] &= ~(127u << 6);
			}
			memcpy(at, words, 8);
			again = true;
		}
	}
	remove(file.c_str());
	auto ops = DecodeMatrix(bytes);
	for (auto& op : ops)
		if (const auto it = loads.find(op.address); it != loads.end()) op.args.at(0).value = it->second;
	for (auto& op : ops)
		if (ranges::find(buffers, op.address) != buffers.end())
		{
			if (!op.name.starts_with("buffer_") || op.args.at(2).kind != Operand::Scalar || op.args[2].value != 0u || op.args[2].count != 4u) Fail("the descriptor of " + op.text);
			op.args[2].value = 104u;
		}
	for (auto& op : ops)
		if (ranges::find(bases, op.address) != bases.end())
		{
			if (!op.name.starts_with("s_buffer_load") || op.args.at(1).kind != Operand::Scalar || op.args[1].value != 0u || op.args[1].count != 4u) Fail("the descriptor of " + op.text);
			op.args[1].value = 104u;
		}
	return ops;
}

const Program& ProgramOf(const aco::AcoRdna2Kernel& k)
{
	static map<string, Program> programs;
	auto& program = programs[k.name];
	if (program.ops.empty())
	{
		const auto object = pack.Find(size_t(&k - aco::kAcoRdna2Kernels), 0x36);
		if (object.elf.empty() || object.threads != k.threads) Fail(string("no object for ") + k.name);
		const vector<unsigned char> bytes(object.elf.begin(), object.elf.end());
		const string text(bytes.begin(), bytes.end());
		const auto field = [&](const string& name) {
			const auto* p = bytes.data() + text.find(name) + name.size();
			return *p < 128 ? U(*p) : *p == 0xCC ? U(p[1]) : *p == 0xCD ? U(p[1]) << 8 | p[2] : (Fail("metadata"), 0u);
		};
		if (field(".wavefront_size") != 32 || field(".user_sgprs") != 16) Fail("metadata");
		program = { Decoded(bytes), object.threads, field(".vgpr_count"), field(".lds_size") };
	}
	return program;
}

// Beside what it is told to write nothing may change: the caller compares the whole buffer
void Dispatch(Bench& b, const aco::AcoRdna2Kernel& k, initializer_list<U> constants, initializer_list<pair<U, aco::Memory>> buffers, U x, U y)
{
	const aco::Chip chip = aco::Rdna2ChipOf(0x1002, 0x73bf);
	aco::Rdna2Words words;
	words.Constants({ constants.begin(), constants.size() });
	for (const auto& [binding, memory] : buffers) words.Buffer(binding, chip, memory);
	if (!words.valid) Fail("the constants");
	auto& spill = b.Add(VaSpill, 4096);
	copy_n(words.words, words.used, spill.begin() + 4); // 16 bytes of the driver's own come first. What isn't set isn't known
	for (U gy = 0; gy < y; gy++)
		for (U gx = 0; gx < x; gx++) Group(ProgramOf(k), b.memory, gx, gy, b.random);
}

void Put(vector<U>& expected, size_t dword, U k, U value)
{
	auto& e = expected.at(dword);
	e = (e & ~(0xFFu << (8 * k))) | (value & 0xFF) << (8 * k);
	value &= 0xFF, compared++, varied += value != 0 && value != 127 && value != 0x80;
}

void Same(const aco::AcoRdna2Kernel& k, const Bench& b, const vector<U>& output, const vector<U>& expected, U w, U h, U x, U y)
{
	size_t different = 0;
	for (size_t i = 0; i < output.size(); i++) different += output[i] != expected[i];
	if (different) Fail(string(k.name) + " " + to_string(w) + "x" + to_string(h) + ": " + to_string(different) + " words differ");
	printf("%-20s %3ux%-3u the same bytes, %u x %u groups of %u, %u reads past an end\n", k.name, w, h, x, y, k.threads, b.memory.outside);
	fflush(stdout);
	runs++;
}

// PortUNetConvDot.comp's layers
void UNet(const aco::AcoRdna2Kernel& k, U outW, U outH)
{
	const auto& s = Layers[k.layer];
	Bench b(k.layer * 100 + outW);
	const U convW = s.kind == 'p' ? 2 * outW : outW, convH = s.kind == 'p' ? 2 * outH : outH;
	const auto sized = [](U w, U h, U c) { const U p = (w + 15) / 16 * 16 + 18, r = h + 4; return ::Tensor{ w, h, p, r, c / 16 * r * p * 16 + 65536 }; };
	const auto out = sized(outW, outH, s.out), skip = sized(outW, outH, s.in);
	const auto in = s.kind == 'p' ? sized(convW - (outW & 1), convH - (outH & 1), s.in) : s.kind == 'u' ? sized((outW + 1) / 2, (outH + 1) / 2, s.in) : sized(outW, outH, s.in);
	auto &input = b.Add(VaA, in.bytes), &weights = b.Add(VaB, s.out * s.in * 9), &params = b.Add(VaC, (s.out * 8 + 4095) / 4096 * 4096), &output = b.Add(VaD, out.bytes),
		&skips = b.Add(VaE, skip.bytes);
	uniform_real_distribution<float> scale(0.5f, 1.5f), bias(-20.0f, 60.0f); // over the whole range, with some clamped at both ends
	for (U i = 0; i < s.out; i++)
	{
		params[i] = bit_cast<U>(scale(b.random) * 60.0f / (5461.0f * sqrt(float(s.in * 9))));
		params[s.out + i] = bit_cast<U>(bias(b.random));
	}
	const auto groups = xefg_network_port::UNetDotGroups(k, outW, outH, s.out);
	const auto before = output;
	const bool up = s.kind == 'u';
	Dispatch(b, k, { convW, convH, out.padded, 0, in.rows, in.padded, outW, outH, out.rows, 0, up ? skip.padded : 0, up ? skip.rows : 0 },
		{ { 1, { VaA, in.bytes } }, { 2, { VaB, weights.size() * 4 } }, { 3, { VaC, params.size() * 4 } }, { 4, { VaC + s.out * 4, (params.size() - s.out) * 4 } },
			{ 5, { VaD, out.bytes } }, { up ? 6u : 1u, { up ? VaE : VaA, up ? skip.bytes : in.bytes } } }, groups.x, groups.y);
	Reference r{ s, in, out, skip, input, weights, params, skips, convW, convH, {} };
	if (up) r.Upsample();
	auto expected = before;
	for (U oc = 0; oc < s.out; oc++)
		for (U y = 0; y < outH; y++)
			for (U x = 0; x < outW; x++) Put(expected, ((oc / 16 * out.rows + y + 1) * out.padded + x + 1) * 4 + oc % 16 / 4, oc % 4, r.Output(x, y, oc));
	Same(k, b, output, expected, outW, outH, groups.x, groups.y);
}

// PortConvDot.comp's, for the two motion networks: 224 channels, or 64, and the layers before them that halve the picture
void Motion(const aco::AcoRdna2Kernel& k, U w, U h, bool other)
{
	const string name = k.name;
	const U channels = name.find("Refine") != string::npos ? 64 : 224, stride = name.ends_with("Stride2") ? 2 : 1, from = channels / stride, blocks = from / 16;
	Bench b(channels * 100 + w + other);
	const U padded = (w + 15) / 16 * 16 + 18, inW = stride * w, inH = stride * h, inPadded = (inW + 15) / 16 * 16 + 18 + (other ? 16 : 0);
	const size_t bytes = size_t{ channels / 16 } * (h + 2) * padded * 16 + 65536, inBytes = size_t{ blocks } * (inH + 2) * inPadded * 16 + 65536;
	auto &input = b.Add(VaA, inBytes), &weights = b.Add(VaB, channels * from * 9), &params = b.Add(VaC, channels * 8), &output = b.Add(VaD, bytes);
	for (U i = 0; i < channels; i++)
	{
		params[2 * i] = U(I(b.random() % 100001) - 50000);
		params[2 * i + 1] = other ? U(-I(b.random() % 700)) : U(b.random() % 700);
	}
	const U limit = other ? 1u << 17 : 1u << 19, positive = other ? 1500 : 2000, shiftP = channels == 64 ? 21 : 22, shiftN = shiftP - 1;
	auto groups = xefg_network_port::ConvDotGroups(k, w, h, channels);
	if (k.channelsFirst) swap(groups.x, groups.y);
	const auto before = output;
	Dispatch(b, k, { w, h, padded, positive, shiftP | shiftN << 8, 0, inH, inPadded, limit },
		{ { 1, { VaA, inBytes } }, { 2, { VaB, weights.size() * 4 } }, { 3, { VaC, params.size() * 4 } }, { 4, { VaD, bytes } } }, groups.x, groups.y);
	auto expected = before;
	for (U oc = 0; oc < channels; oc++)
		for (U y = 0; y < h; y++)
			for (U x = 0; x < w; x++)
			{
				I sum = 0;
				for (U tap = 0; tap < 9; tap++)
					for (U cb = 0; cb < blocks; cb++)
						for (U d = 0; d < 4; d++)
							sum += I(Dot(input[((size_t{ cb } * (inH + 2) + y * stride + tap / 3) * inPadded + x * stride + tap % 3) * 4 + d], weights[oc / 16 * (9 * blocks * 64) + oc % 16 * 4 + (tap * blocks + cb) * 64 + d]));
				const I v = clamp(sum + I(params[2 * oc]), -I(limit), I(limit) - 1), negative = I(params[2 * oc + 1]);
				const I result = ((I(positive) * max(v, 0) + I(1u << (shiftP - 1))) >> shiftP) + ((min(v, 0) * negative + I(1u << (shiftN - 1))) >> shiftN);
				Put(expected, ((size_t{ oc / 16 } * (h + 2) + y + 1) * padded + x + 1) * 4 + oc % 16 / 4, oc % 4, U(clamp(result, -128, 127)));
			}
	Same(k, b, output, expected, w, h, groups.x, groups.y);
}

// PortUNetUp.comp's: what the U-Net's layer 5 reads, 64 channels at the size of its skip tensor
void Up(const aco::AcoRdna2Kernel& k, U w, U h)
{
	constexpr U kChannels = 64;
	Bench b(w);
	const auto sized = [](U tw, U th) { const U p = (tw + 15) / 16 * 16 + 18, r = th + 4; return ::Tensor{ tw, th, p, r, kChannels / 16 * r * p * 16 + 65536 }; };
	const auto low = sized((w + 1) / 2, (h + 1) / 2), skip = sized(w, h), out = sized(w, h);
	auto &lows = b.Add(VaA, low.bytes), &skips = b.Add(VaB, skip.bytes), &output = b.Add(VaC, out.bytes);
	const auto before = output;
	const U x = (w * h + 63) / 64, y = kChannels / 16;
	Dispatch(b, k, { w, h, out.padded, out.rows, low.padded, low.rows, skip.padded, skip.rows },
		{ { 1, { VaA, low.bytes } }, { 2, { VaB, skip.bytes } }, { 3, { VaC, out.bytes } } }, x, y);
	auto expected = before;
	const auto byte = [](const vector<U>& t, const ::Tensor& of, U cb, U py, U px, U c) { return I(int8_t(t.at(((cb * of.rows + py) * of.padded + px) * 4 + c / 4) >> (8 * (c % 4)))); };
	for (U cb = 0; cb < kChannels / 16; cb++)
		for (U py = 0; py < h; py++)
			for (U px = 0; px < w; px++)
				for (U c = 0; c < 16; c++)
				{
					const U ny = py / 2 + 1, nx = px / 2 + 1, fy = py & 1 ? ny + 1 : ny - 1, fx = px & 1 ? nx + 1 : nx - 1;
					const I sum = byte(lows, low, cb, ny, nx, c) * 9 + byte(lows, low, cb, fy, fx, c) + (byte(lows, low, cb, fy, nx, c) + byte(lows, low, cb, ny, fx, c)) * 3;
					Put(expected, ((cb * out.rows + py + 1) * out.padded + px + 1) * 4 + c / 4, c % 4, U(clamp(byte(skips, skip, cb, py + 1, px + 1, c) + sum / 16, 0, 127)));
				}
	Same(k, b, output, expected, w, h, x, y);
}
} // namespace

int main(int argc, char** argv)
{
	if (argc < 2) Fail("aco_rdna2_test <aco_rdna2.bin> [kernel's name]");
	ifstream from(argv[1], ios::binary);
	const vector<uint8_t> file((istreambuf_iterator<char>(from)), {});
	if (!pack.Open(file, aco::kRdna2Kernels)) Fail("the file");
	if (aco::Pack{}.Open(file)) Fail("the file of RDNA 2 is taken for the other one"); // it has more kernels than that one
	// All seven chips have the same code, and each has a card's number
	for (const U device : { 0x73bf, 0x73df, 0x73ff, 0x163f, 0x743f, 0x1681, 0x164e })
	{
		const auto chip = aco::Rdna2ChipOf(0x1002, device);
		if (!chip || chip.Format() != 0x31016FAC || aco::ChipOf(0x1002, device)) Fail("a card's chip");
		for (size_t k = 0; k < aco::kRdna2Kernels; k++)
			if (pack.Find(k, chip.machine).elf.data() != pack.Find(k, 0x36).elf.data() || pack.Find(k, chip.machine).elf.empty()) Fail("a chip's kernel");
	}
	for (const U device : { 0x7550, 0x744c, 0x73f0, 0x731f, 0x15bf })
		if (aco::Rdna2ChipOf(0x1002, device)) Fail("another card's chip");
	if (aco::Rdna2ChipOf(0x10de, 0x73bf)) Fail("another maker's card");

	Cpu = "gfx1030", LastWord = 0x31016FAC;
	More = [](Op& op) { return MoreOps(op, false); };
	// The metadata's registers: s2 to s5 the four tables, which these kernels don't have, s6 where the constants are. Behind the 16 come the group's numbers and the wave's
	Start = [](Wave& w, U, U, U) { w.s[6] = U(VaSpill); };
	for (const auto& k : aco::kAcoRdna2Kernels)
	{
		if (argc > 2 && string(argv[2]) != k.name) continue;
		if (k.what == aco::AcoRdna2Kernel::Motion)
			for (const auto& [w, h] : string(k.name).find("Refine") != string::npos ? vector<pair<U, U>>{ { 37, 11 }, { 61, 34 } } : vector<pair<U, U>>{ { 30, 17 }, { 7, 3 } })
				for (const bool other : { false, true }) Motion(k, w, h, other);
		else // an odd size, one of whole tiles, and one smaller than a tile
			for (const auto& [w, h] : { pair<U, U>{ 37, 11 }, { 64, 16 }, { 5, 3 } })
				k.what == aco::AcoRdna2Kernel::Up ? Up(k, w, h) : UNet(k, w, h);
	}
	printf("PASS %u runs, %llu bytes compared, %.0f%% of them not clamped\n", runs, static_cast<unsigned long long>(compared), 100.0 * double(varied) / double(compared));
}
