// SPDX-License-Identifier: GPL-3.0-or-later
//
// AcoPalBinary.h: the kernels of aco_unet.bin inside a binary as AMD's Vulkan driver makes them, on the emulator of aco_unet_test.cpp for all ten chips. A wave starts with
// the registers that the new metadata name, and the constants are where those say, so that a wrong one reads something else. Each step has to write the same
// bytes as the plain sums. And what is refused: binaries that aren't whole, aren't the driver's, or say something that isn't known.
//
// The driver's binaries are made up here after what LLPC, AMD's compiler, is known to write. No driver of AMD's has seen any of this.
//
// C++23, clang's llvm-objdump. usage: aco_vulkan_test <aco_unet.bin> [machine]
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type" // its main ends without one
#define main AcoUNetTest
#include "aco_unet_test.cpp"
#undef main
#pragma GCC diagnostic pop
#include "../../src/MfgPort/Aco/AcoPalBinary.h"

namespace pal = xefg_aco::pal;

namespace
{
using Bytes = vector<uint8_t>;

// As the driver would compile one of the shells. older: with the registers by number, too
Bytes Driver(uint32_t flags, const vector<uint32_t>& userData, U shared, bool older = false)
{
	const auto map = [](initializer_list<pair<const char*, pal::Value>> all) {
		pal::Value v;
		v.kind = pal::Value::Kind::Map;
		for (const auto& [key, value] : all) v.Set(key, value);
		return v;
	};
	const auto list = [](vector<pal::Value> all) { pal::Value v; v.kind = pal::Value::Kind::Array, v.items = move(all); return v; };
	const auto of = [](uint64_t n) { return pal::Value::Of(n); };
	const auto is = [](bool b) { return pal::Value::Is(b); };
	vector<pal::Value> registers{ of(0x10000000) };
	for (const U n : userData) registers.push_back(of(n));
	registers.resize(32, of(pal::kNone));
	const auto stage = map({ { ".entry_point_symbol", pal::Value::Named("_amdgpu_cs_main") }, { ".lds_size", of(shared) }, { ".sgpr_count", of(16) }, { ".vgpr_count", of(4) },
		{ ".vgpr_count_max", of(256) }, { ".float_mode", of(0xC0) }, { ".user_data_reg_map", list(registers) }, { ".user_sgprs", of(registers.size()) }, { ".wgp_mode", is(false) },
		{ ".scratch_en", is(false) }, { ".a_new_one", list({ of(300), of(70000), of(5000000000ull), pal::Value{} }) } });
	auto pipeline = map({ { ".api", pal::Value::Named("Vulkan") }, { ".compute_registers", map({ { ".tgid_x_en", is(true) }, { ".tgid_y_en", is(false) } }) },
		{ ".hardware_stages", map({ { ".cs", stage } }) }, { ".spill_threshold", of(65535) }, { ".user_data_limit", of(3) },
		{ ".name_that_takes_more_than_thirty_two_characters", pal::Value::Named(string(40, 'x')) } });
	if (older)
	{
		pal::Value numbered;
		numbered.kind = pal::Value::Kind::Map;
		for (const U n : { 0x2E07u, 0x2E40u, 0x2E41u, 0x2E4Fu, 0x2E50u }) numbered.items.push_back(of(n)), numbered.items.push_back(of(7));
		pipeline.Set(".registers", numbered);
	}
	const Bytes code(128, 0xBF), note{ 4, 0, 0, 0, 4, 0, 0, 0, 11, 0, 0, 0, 'A', 'M', 'D', 0, 1, 2, 3, 4 };
	return pal::Save(flags, code, note, map({ { "amdpal.pipelines", list({ pipeline }) }, { "amdpal.version", list({ of(3), of(8) }) } }), "_amdgpu_cs_main");
}

// Where the three shells say it is
pal::Places Asked(const pal::Places& p, const char** why = nullptr)
{
	pal::Object o[3];
	const Bytes files[]{ Driver(0x4E, { p.written }, 0), Driver(0x4E, { p.read, p.written }, 0), Driver(0x4E, { p.written, p.read, p.push, p.push + 1 }, 64) };
	for (U i = 0; i < 3; i++) Expect(pal::Open(files[i], o[i]) == nullptr, "a shell's binary opens");
	pal::Places found;
	const char* const w = pal::Find(o[0], o[1], o[2], found);
	if (why) *why = w;
	return found;
}

void Refusals()
{
	const aco::Chip chip = aco::ChipOf(0x1002, 0x7550);
	const auto kernel = pack.Find(aco::Kernel::Conv10, chip.machine).elf, big = pack.Find(aco::Kernel::TailInterior, chip.machine).elf;
	const pal::Places places{ 0, 1, 2 };
	const Bytes shell = Driver(0x4E, { 0, 1, 2, 3 }, 64 * 1024);
	Bytes made;
	const auto refused = [&](span<const uint8_t> s, span<const uint8_t> k, const pal::Places& p, const char* as) {
		const char* const why = pal::Put(s, k, p, made);
		if (!why || !made.empty() || (as && string(as) != why)) Fail(string("refused as ") + (why ? why : "nothing") + ", not " + (as ? as : "anything"));
	};
	Expect(pal::Put(shell, kernel, places, made) == nullptr && !made.empty(), "a kernel in a shell");
	pal::Object o;
	Expect(pal::Open(made, o) == nullptr && o.flags == 0x4E && o.notes.size() == 20 && pal::Registers(o) == vector<uint32_t>{ 0, 1 }, "what was made opens, with the driver's note");
	Expect(o.Pipeline()->Find(".spill_threshold")->number == 2 && o.Pipeline()->Find(".user_data_limit")->number == 50, "what the driver has to hand over");
	Expect(o.Stage()->Find(".a_new_one") && o.Stage()->Find(".a_new_one")->items.size() == 4 && o.Stage()->Find(".a_new_one")->items[2].number == 5000000000ull, "what isn't known stays");
	Expect(o.Pipeline()->Find(".name_that_takes_more_than_thirty_two_characters")->bytes == string(40, 'x'), "a long name stays");

	refused({}, kernel, places, "no_pal_elf");
	refused(kernel.first(100), kernel, places, nullptr);
	for (size_t cut = 1; cut < shell.size(); cut += 7) refused(span(shell).first(cut), kernel, places, nullptr);
	auto bad = shell;
	bad[7] = 0; // another system's
	refused(bad, kernel, places, "no_pal_elf");
	refused(shell, kernel, { 0, 1, 17 }, "kernel"); // push constants further than the first lines can say
	refused(shell, kernel, {}, "kernel");
	refused(shell, shell, places, "kernel_start"); // not one of ours
	refused(Driver(0x4E, { 0, 1, 2, 3 }, 4096), big, places, "shared_memory");
	// Whatever is broken in it, it doesn't read beside it, and what is made of it opens
	mt19937 random(3);
	for (U i = 0; i < 20000; i++)
	{
		bad = shell;
		for (U n = random() % 4 + 1; n; n--) bad[random() % bad.size()] = uint8_t(random());
		if (pal::Put(bad, kernel, places, made) == nullptr) Expect(pal::Open(made, o) == nullptr, "a broken one that was taken");
	}

	const auto older = Driver(0x4E, { 0, 1, 2, 3 }, 64 * 1024, true);
	Expect(pal::Put(older, kernel, places, made) == nullptr && pal::Open(made, o) == nullptr, "a driver that numbers the registers");
	auto* const numbered = o.Pipeline()->Find(".registers");
	Expect(numbered->items.size() == 10 && numbered->Find(0x2E42u)->number == 0 && numbered->Find(0x2E45u)->number == 1 && numbered->Find(0x2E46u)->number == pal::kSpillTable &&
		!numbered->Find(0x2E40u) && !numbered->Find(0x2E4Fu) && numbered->Find(0x2E07u) && numbered->Find(0x2E50u), "its registers");

	const char* why = nullptr;
	for (const pal::Places p : { pal::Places{ 0, 1, 2 }, { 1, 0, 2 }, { 48, 49, 0 }, { 0, 60, 5 }, { 9, 8, 16 } })
	{
		const auto f = Asked(p, &why);
		Expect(!why && f.read == p.read && f.written == p.written && f.push == p.push, "where the driver has them");
	}
	for (const pal::Places p : { pal::Places{ 0, 1, 17 }, { 3, 2, 4 }, { 20, 1, 2 }, { 200, 1, 2 } })
		Expect((Asked(p, &why), p.push == 4) ? !why : why != nullptr, "places that can't be");
	pal::Object a, c, w;
	const Bytes one = Driver(0x4E, { 1 }, 0), other = Driver(0x4E, { 0, 2 }, 0), all = Driver(0x4E, { 0, 1, 2, 4 }, 0);
	pal::Places f;
	Expect(!pal::Open(one, a) && !pal::Open(other, c) && !pal::Open(all, w) && pal::Find(a, c, w, f) && !f.Known(), "shells that don't fit together");

	for (const U pci : kCards)
		Expect(pal::ChipOfMachine(aco::ChipOf(0x1002, pci).machine).name == string(aco::ChipOf(0x1002, pci).name), "a chip by its machine");
	Expect(!pal::ChipOfMachine(0) && !pal::ChipOfMachine(0x36), "machines without kernels");
}

// The file again, with every kernel in a driver's binary
Bytes Inside(const pal::Places& places)
{
	aco::PackHead head;
	memcpy(&head, file.data(), sizeof(head));
	Bytes made(file.begin(), file.begin() + sizeof(head) + head.entries * sizeof(aco::PackEntry));
	for (U i = 0; i < head.entries; i++)
	{
		aco::PackEntry e;
		const size_t at = sizeof(head) + i * sizeof(e);
		memcpy(&e, file.data() + at, sizeof(e));
		made.resize((made.size() + 7) & ~size_t(7));
		span<const uint8_t> elf(file.data() + e.at, e.bytes);
		Bytes put(elf.begin(), elf.end());
		// The composition's has another root signature, and isn't for Vulkan
		if (e.kernel != U(aco::Kernel::TailCompose))
			if (const char* const why = pal::Put(Driver(e.machine, { places.read, places.written, places.push, places.push + 1 }, 32768), elf, places, put)) Fail(string("a kernel in a shell: ") + why);
		e.at = U(made.size()), e.bytes = U(put.size());
		memcpy(made.data() + at, &e, sizeof(e));
		made.insert(made.end(), put.begin(), put.end());
	}
	return made;
}
} // namespace

int main(int argc, char** argv)
{
	if (argc < 2) Fail("usage: aco_vulkan_test <aco_unet.bin> [machine]");
	ifstream f(argv[1], ios::binary);
	file.assign(istreambuf_iterator<char>(f), {});
	const auto whole = file;
	if (!pack.Open(file)) Fail("can't open the pack");
	Refusals();
	printf("What is refused, and where things are: fine\n");
	U turn = 0;
	for (const U pci : kCards)
	{
		const auto chip = aco::ChipOf(0x1002, pci);
		const bool gfx12 = chip.family == aco::Family::Rdna4;
		const U way = turn++ % 3;
		if (argc > 2 && U(atoi(argv[2])) != chip.machine) continue;
		// The sets before the constants, behind them, and with a gap
		const pal::Places places = Asked(array<pal::Places, 3>{ { { 0, 1, 2 }, { 49, 48, 0 }, { 3, 70, 9 } } }[way]);
		file = whole;
		file = Inside(places);
		if (!pack.Open(file)) Fail("the file with the driver's binaries");
		Cpu = Known(chip) == chip.machine ? chip.name : "gfx1150";
		LastWord = chip.Format();
		More = [=](Op& op) { return MoreOps(op, gfx12); };
		pal::Object o;
		Expect(pal::Open(pack.Find(aco::Kernel::TailInterior, chip.machine).elf, o) == nullptr, "what a wave starts with");
		vector<uint64_t> map;
		for (const auto& v : o.Stage()->Find(".user_data_reg_map")->items) map.push_back(v.number);
		const U registers = U(o.Stage()->Find(".user_sgprs")->number), from = U(o.Pipeline()->Find(".spill_threshold")->number);
		Expect(from == places.push && registers == (gfx12 ? 9u : 16u) && o.Pipeline()->Find(".compute_registers")->Find(".tgid_z_en")->number == 1, "the metadata");
		Start = [=](Wave& w, U wave, U gx, U gy) {
			for (U i = 0; i < registers; i++)
			{
				const auto n = map[i];
				// The memory that the constants are in begins with user data 0. Run() puts the first constant 16 bytes into it
				w.s[i] = n == places.read ? tables[0] : n == places.written ? tables[3] : n == pal::kSpillTable ? U(VaSpill) + 16 - 4 * places.push : 0xBAD00000 + i;
			}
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
				Step(chip, step, full, 37, 11, false);
				Step(chip, step, full, 53, 21, true);
			}
		printf("%s: every step writes the same bytes as the plain sums, with the sets at %u and %u and the constants from %u\n", chip.name, places.read, places.written, places.push), fflush(stdout);
	}
	if (runs) printf("PASS %u steps, %llu bytes, %.0f%% of them not clamped\n", runs, (unsigned long long)compared, 100.0 * varied / compared);
}
