#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// One of ACO's kernels inside a pipeline that AMD's Vulkan driver for Windows has compiled itself. VK_KHR_pipeline_binary gives a pipeline's binary out and takes one
// back. What it holds there is an ELF for PAL, the layer that the Direct3D 12 and the Vulkan driver share, so the kernels of aco_unet.bin fit into it: their
// code takes the place of the driver's, and the metadata say where the driver puts what the kernel is given. No Windows and no Vulkan here: AcoVulkan.h asks the
// driver, tests/aco runs the result on its emulator.
//
// The driver numbers what a shader is given ("user data"): a register each for the sets' addresses and one for every word of the push constants. Which number is which
// is up to the driver, so three little shaders with the same pipeline layout (AcoShell.h) are compiled and the numbers read from their metadata.
//
// That this works, and what of the metadata has to change, is known from d4r (countervolts, GPL-3.0-only), which runs HIP's kernels this way, see NOTICE.md. None of its
// code is here.

#include "AcoUNetPolicy.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xefg_aco::pal
{

inline constexpr uint32_t kNone = 0xFFFFFFFFu, kOwn = 0x10000000u, kSpillTable = 0x10000002u; // from kOwn on they are PAL's own, and nothing that the app sets
inline constexpr uint32_t kMostEntries = 128u; // more than any driver has

// ---- MessagePack, which the metadata are in ---------------------------------------------------------------------------------------------------

struct Value
{
	enum class Kind : uint8_t { Nil, Bool, Number, Raw, Text, Array, Map };
	Kind kind = Kind::Nil;
	uint64_t number = 0u;         // of a Bool too
	std::string bytes;            // Text, or Raw: a value that is only passed on, as it was
	std::vector<Value> items;     // of a Map: key, value, key, value

	static Value Of(uint64_t n) { Value v; v.kind = Kind::Number, v.number = n; return v; }
	static Value Is(bool b) { Value v; v.kind = Kind::Bool, v.number = b; return v; }
	static Value Named(std::string_view s) { Value v; v.kind = Kind::Text, v.bytes = s; return v; }

	Value* Find(std::string_view key) noexcept
	{
		if (kind == Kind::Map)
			for (size_t i = 0u; i + 1u < items.size(); i += 2u)
				if (items[i].kind == Kind::Text && items[i].bytes == key)
					return &items[i + 1u];
		return nullptr;
	}
	Value* Find(uint64_t key) noexcept
	{
		if (kind == Kind::Map)
			for (size_t i = 0u; i + 1u < items.size(); i += 2u)
				if (items[i].kind == Kind::Number && items[i].number == key)
					return &items[i + 1u];
		return nullptr;
	}
	void Set(std::string_view key, Value value)
	{
		if (Value* const there = Find(key))
			*there = std::move(value);
		else
			items.push_back(Named(key)), items.push_back(std::move(value));
	}
};

class Reader
{
public:
	explicit Reader(std::span<const uint8_t> in) noexcept : in_(in) {}

	bool Read(Value& v, uint32_t depth = 0u)
	{
		const size_t start = at_;
		uint64_t n = 0u;
		if (at_ >= in_.size() || depth > 24u)
			return false;
		const uint8_t c = in_[at_++];
		if (c < 0x80u)
			return v = Value::Of(c), true;
		if (c < 0x90u)
			return Items(v, Value::Kind::Map, 2u * (c & 15u), depth);
		if (c < 0xA0u)
			return Items(v, Value::Kind::Array, c & 15u, depth);
		if (c < 0xC0u)
			return Text(v, c & 31u);
		switch (c)
		{
		case 0xC0u: v = {}; return true;
		case 0xC2u: case 0xC3u: v = Value::Is(c == 0xC3u); return true;
		case 0xCCu: case 0xCDu: case 0xCEu: case 0xCFu: return Big(1u << (c - 0xCCu), n) && (v = Value::Of(n), true);
		case 0xD9u: case 0xDAu: case 0xDBu: return Big(1u << (c - 0xD9u), n) && Text(v, n);
		case 0xDCu: case 0xDDu: return Big(c == 0xDCu ? 2u : 4u, n) && Items(v, Value::Kind::Array, n, depth);
		case 0xDEu: case 0xDFu: return Big(c == 0xDEu ? 2u : 4u, n) && Items(v, Value::Kind::Map, 2u * n, depth);
		// Nothing here looks at these: numbers below 0, floats and bytes
		case 0xC4u: case 0xC5u: case 0xC6u: return Big(1u << (c - 0xC4u), n) && Skip(v, start, n);
		case 0xCAu: return Skip(v, start, 4u);
		case 0xCBu: return Skip(v, start, 8u);
		case 0xD0u: case 0xD1u: case 0xD2u: case 0xD3u: return Skip(v, start, uint64_t(1u) << (c - 0xD0u));
		default: return c >= 0xE0u && Skip(v, start, 0u);
		}
	}
	bool Ended() const noexcept { return at_ == in_.size(); }

private:
	bool Big(uint32_t bytes, uint64_t& n) noexcept
	{
		if (bytes > in_.size() - at_)
			return false;
		for (n = 0u; bytes; --bytes)
			n = n << 8u | in_[at_++];
		return true;
	}
	bool Text(Value& v, uint64_t n)
	{
		if (n > in_.size() - at_)
			return false;
		v = Value::Named({ reinterpret_cast<const char*>(in_.data()) + at_, static_cast<size_t>(n) });
		at_ += static_cast<size_t>(n);
		return true;
	}
	bool Skip(Value& v, size_t start, uint64_t n)
	{
		if (n > in_.size() - at_)
			return false;
		at_ += static_cast<size_t>(n);
		v = {};
		v.kind = Value::Kind::Raw;
		v.bytes.assign(reinterpret_cast<const char*>(in_.data()) + start, at_ - start);
		return true;
	}
	bool Items(Value& v, Value::Kind kind, uint64_t n, uint32_t depth)
	{
		if (n > in_.size() - at_) // each has a byte at least
			return false;
		v = {};
		v.kind = kind;
		v.items.resize(static_cast<size_t>(n));
		for (Value& item : v.items)
			if (!Read(item, depth + 1u))
				return false;
		return true;
	}
	std::span<const uint8_t> in_;
	size_t at_ = 0u;
};

inline void Write(std::vector<uint8_t>& out, const Value& v)
{
	const auto big = [&](uint8_t tag, uint32_t bytes, uint64_t n) {
		out.push_back(tag);
		while (bytes)
			out.push_back(static_cast<uint8_t>(n >> (8u * --bytes)));
	};
	const auto count = [&](size_t n, uint8_t few, size_t fewer, uint8_t tag16) {
		n < fewer ? out.push_back(static_cast<uint8_t>(few | n)) : n < 0x10000u ? big(tag16, 2u, n) : big(static_cast<uint8_t>(tag16 + 1u), 4u, n);
	};
	switch (v.kind)
	{
	case Value::Kind::Nil: out.push_back(0xC0u); break;
	case Value::Kind::Bool: out.push_back(v.number ? 0xC3u : 0xC2u); break;
	case Value::Kind::Number:
		v.number < 0x80u ? out.push_back(static_cast<uint8_t>(v.number)) : v.number < 0x100u ? big(0xCCu, 1u, v.number) : v.number < 0x10000u ? big(0xCDu, 2u, v.number) :
			v.number <= UINT32_MAX ? big(0xCEu, 4u, v.number) : big(0xCFu, 8u, v.number);
		break;
	case Value::Kind::Text:
		v.bytes.size() >= 32u && v.bytes.size() < 0x100u ? big(0xD9u, 1u, v.bytes.size()) : count(v.bytes.size(), 0xA0u, 32u, 0xDAu);
		[[fallthrough]];
	case Value::Kind::Raw: out.insert(out.end(), v.bytes.begin(), v.bytes.end()); break;
	case Value::Kind::Array: count(v.items.size(), 0x90u, 16u, 0xDCu); break;
	case Value::Kind::Map: count(v.items.size() / 2u, 0x80u, 16u, 0xDEu); break;
	}
	for (const Value& item : v.items)
		Write(out, item);
}

// ---- The ELF ----------------------------------------------------------------------------------------------------------------------------------

template <class T>
T At(std::span<const uint8_t> b, uint64_t at) noexcept
{
	T v{};
	if (at <= b.size() && sizeof(T) <= b.size() - at)
		std::memcpy(&v, b.data() + at, sizeof(T));
	return v;
}

struct Object
{
	uint32_t flags = 0u;                   // e_flags: the machine is the lowest byte
	std::span<const uint8_t> code;         // .text
	std::vector<uint8_t> notes;            // all but the metadata, as they are
	Value metadata;
	uint8_t Machine() const noexcept { return static_cast<uint8_t>(flags); }

	Value* Pipeline() noexcept
	{
		Value* const all = metadata.Find("amdpal.pipelines");
		return all && all->kind == Value::Kind::Array && all->items.size() == 1u ? all->items.data() : nullptr;
	}
	Value* Stage() noexcept
	{
		Value* const p = Pipeline();
		Value* const s = p ? p->Find(".hardware_stages") : nullptr;
		return s ? s->Find(".cs") : nullptr;
	}
};

// Null when it is one. Otherwise what is wrong with it, for the log
inline const char* Open(std::span<const uint8_t> file, Object& o)
{
	o = {};
	if (file.size() < 64u || std::memcmp(file.data(), "\177ELF\2\1\1\101", 8u) != 0 || At<uint16_t>(file, 18u) != 224u)
		return "no_pal_elf";
	o.flags = At<uint32_t>(file, 48u);
	const uint64_t table = At<uint64_t>(file, 40u);
	const uint32_t sections = At<uint16_t>(file, 60u);
	if (At<uint16_t>(file, 58u) != 64u || table > file.size() || sections * 64ull > file.size() - table)
		return "elf_sections";
	bool found = false;
	for (uint32_t i = 0u; i < sections; ++i)
	{
		const uint64_t h = table + i * 64ull, flags = At<uint64_t>(file, h + 8u), at = At<uint64_t>(file, h + 24u), bytes = At<uint64_t>(file, h + 32u);
		const uint32_t type = At<uint32_t>(file, h + 4u);
		if (type == 0u || type == 8u || bytes == 0u) // nothing in the file
			continue;
		if (at > file.size() || bytes > file.size() - at)
			return "elf_sections";
		const auto section = file.subspan(static_cast<size_t>(at), static_cast<size_t>(bytes));
		if (type == 4u || type == 9u)
			return "elf_relocations";
		if (type == 1u && (flags & 4u) != 0u) // code
		{
			if (!o.code.empty())
				return "elf_code_twice";
			o.code = section;
		}
		if (type != 7u)
			continue;
		for (size_t n = 0u; n + 12u <= section.size();)
		{
			const uint64_t name = (At<uint32_t>(section, n) + 3ull) & ~3ull, size = At<uint32_t>(section, n + 4u), next = n + 12u + name + ((size + 3u) & ~3ull);
			if (n + 12u + name + size > section.size())
				return "elf_notes";
			const auto note = section.subspan(n, static_cast<size_t>((std::min<uint64_t>)(next, section.size()) - n));
			if (At<uint32_t>(section, n + 8u) != 32u || name != 8u || std::memcmp(section.data() + n + 12u, "AMDGPU", 7u) != 0)
				o.notes.insert(o.notes.end(), note.begin(), note.end()), o.notes.resize((o.notes.size() + 3u) & ~size_t(3));
			else
			{
				Reader r(section.subspan(n + 20u, static_cast<size_t>(size)));
				if (found || !r.Read(o.metadata))
					return "metadata";
				found = true;
			}
			n = static_cast<size_t>(next);
		}
	}
	return o.code.empty() || o.code.size() % 4u != 0u ? "elf_code" : !found || !o.Stage() ? "metadata" : nullptr;
}

// Nothing but what Open reads, and the entry's symbol
inline std::vector<uint8_t> Save(uint32_t flags, std::span<const uint8_t> code, std::span<const uint8_t> notes, const Value& metadata, std::string_view entry)
{
	std::vector<uint8_t> o(256u);
	const auto put = [&o](size_t at, auto v) { std::memcpy(o.data() + at, &v, sizeof(v)); };
	const auto align = [&o](size_t to) { o.resize((o.size() + to - 1u) / to * to); return o.size(); };
	const auto add = [&o](const void* p, size_t n) { o.insert(o.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
	add(code.data(), code.size());

	const size_t note = align(4u);
	add(notes.data(), notes.size());
	std::vector<uint8_t> packed;
	Write(packed, metadata);
	const uint32_t head[3]{ 7u, static_cast<uint32_t>(packed.size()), 32u };
	add(head, sizeof(head)), add("AMDGPU\0", 8u), add(packed.data(), packed.size());
	const size_t noteEnd = align(4u);

	const size_t symbols = align(8u);
	o.resize(symbols + 48u); // none, then the entry: a global function at the code's start
	put(symbols + 24u, uint32_t(1u)), put(symbols + 28u, uint8_t(0x12u)), put(symbols + 30u, uint16_t(1u)), put(symbols + 40u, static_cast<uint64_t>(code.size()));

	const size_t names = o.size();
	std::string strings(1u, '\0');
	strings.append(entry).push_back('\0');
	const auto name = [&strings](const char* s) { const auto at = static_cast<uint32_t>(strings.size()); strings.append(s).push_back('\0'); return at; };
	struct Section { uint32_t name, type; uint64_t flags; size_t at, end; uint32_t link, info; uint64_t align, each; };
	Section all[]{ { name(".text"), 1u, 6u, 256u, 256u + code.size(), 0u, 0u, 256u, 0u }, { name(".note"), 7u, 0u, note, noteEnd, 0u, 0u, 4u, 0u },
		{ name(".symtab"), 2u, 0u, symbols, symbols + 48u, 4u, 1u, 8u, 24u }, { name(".strtab"), 3u, 0u, names, 0u, 0u, 0u, 1u, 0u } };
	add(strings.data(), strings.size());
	all[3].end = o.size();
	const size_t table = align(8u);
	o.resize(table + 5u * 64u);
	for (size_t i = 0u; i < 4u; ++i)
	{
		const size_t h = table + (i + 1u) * 64u;
		put(h, all[i].name), put(h + 4u, all[i].type), put(h + 8u, all[i].flags), put(h + 24u, static_cast<uint64_t>(all[i].at)), put(h + 32u, static_cast<uint64_t>(all[i].end - all[i].at));
		put(h + 40u, all[i].link), put(h + 44u, all[i].info), put(h + 48u, all[i].align), put(h + 56u, all[i].each);
	}
	std::memcpy(o.data(), "\177ELF\2\1\1\101", 8u);
	put(16u, uint16_t(1u)), put(18u, uint16_t(224u)), put(20u, uint32_t(1u)), put(40u, static_cast<uint64_t>(table)), put(48u, flags), put(52u, uint16_t(64u)), put(58u, uint16_t(64u)),
		put(60u, uint16_t(5u)), put(62u, uint16_t(4u));
	return o;
}

// ---- Where the driver has what a shader is given ------------------------------------------------------------------------------------------------

// The layout that the shells and the kernels have: set 0 a texture to read, set 1 one to write, and 48 words of push constants
struct Places
{
	uint32_t read = kNone, written = kNone, push = kNone;
	constexpr bool Known() const noexcept { return read < kMostEntries && written < kMostEntries && push <= 16u; } // 16: what fits into an instruction, see Prologue
	constexpr uint32_t Limit() const noexcept { return (std::max)({ read, written, push + 47u }) + 1u; }
};

// What the app sets of it that comes in registers, without PAL's own
inline std::vector<uint32_t> Registers(Object& o)
{
	std::vector<uint32_t> found;
	Value* const stage = o.Stage();
	Value* const map = stage ? stage->Find(".user_data_reg_map") : nullptr;
	if (map && map->kind == Value::Kind::Array)
		for (const Value& v : map->items)
			if (v.kind == Value::Kind::Number && v.number < kOwn)
				found.push_back(static_cast<uint32_t>(v.number));
	std::sort(found.begin(), found.end());
	return found;
}

// writes: of the shell that only writes the picture. copies: of the one that reads one, too. whole: of the one that reads the first two push constants besides.
// Null when they say where all of it is
inline const char* Find(Object& writes, Object& copies, Object& whole, Places& places)
{
	places = {};
	const auto a = Registers(writes), c = Registers(copies), w = Registers(whole);
	if (a.size() != 1u || c.size() != 2u || w.size() != 4u)
		return "user_data_count";
	Places p;
	p.written = a[0];
	if (c[0] != p.written && c[1] != p.written)
		return "user_data_written";
	p.read = c[0] == p.written ? c[1] : c[0];
	std::vector<uint32_t> rest;
	for (const uint32_t n : w)
		if (n != p.written && n != p.read)
			rest.push_back(n);
	if (rest.size() != 2u || rest[1] != rest[0] + 1u)
		return "user_data_push";
	p.push = rest[0];
	const auto apart = [&p](uint32_t n) { return n < p.push || n >= p.push + 48u; };
	if (!p.Known() || p.read == p.written || !apart(p.read) || !apart(p.written))
		return "user_data_range";
	places = p;
	return nullptr;
}

// ---- The kernel in the driver's binary --------------------------------------------------------------------------------------------------------

// BuildAcoUNet.py's first lines find the constants 16 bytes into the memory that the driver puts them in, and the buffers' descriptors 64 bytes after: Direct3D 12's
// user data 4 and 20. Here they are the push constants', wherever the driver has those. Nothing moves. False: they aren't those lines
inline bool Prologue(std::vector<uint8_t>& code, const Places& p) noexcept
{
	constexpr uint32_t start[]{ 0xBE880102u, 0xBE8A0104u, 0xBE8C0006u, 0xBE804700u };
	uint32_t w[12]{};
	if (code.size() < sizeof(w))
		return false;
	std::memcpy(w, code.data(), sizeof(w));
	if (std::memcmp(w, start, sizeof(start)) != 0 || (w[4] != 0xBF800002u && w[4] != 0xBF880000u) || w[5] != 0xBE830F01u || w[6] != 0x8004FF0Cu || w[7] != 80u)
		return false;
	w[7] = 4u * p.push + 64u;
	for (uint32_t i = 8u; i < 11u; ++i) // s_add_u32 s<n>, s12, 16 after the tables' registers
		if ((w[i] & 0xFF80FFFFu) == 0x8000900Cu)
		{
			w[i] = (w[i] & 0xFFFF00FFu) | (0x80u + 4u * p.push) << 8u;
			std::memcpy(code.data(), w, sizeof(w));
			return true;
		}
		else if ((w[i] & 0xFF80FF00u) != 0xBE800000u) // s_mov_b32
			return false;
	return false;
}

// shell: the driver's, of a shader with the kernel's layout, threads and at least its shared memory. kernel: one of aco_unet.bin. Null when made
inline const char* Put(std::span<const uint8_t> shell, std::span<const uint8_t> kernel, const Places& places, std::vector<uint8_t>& made)
{
	made.clear();
	Object d, k;
	if (const char* const why = Open(shell, d))
		return why;
	if (!places.Known() || Open(kernel, k) != nullptr)
		return "kernel";
	// Set() moves what is beside it: what was found before has to be looked for again
	Value *const p = d.Pipeline(), *s = d.Stage(), *const from = k.Stage(), *const kernels = k.Pipeline();
	Value *registers = p->Find(".compute_registers"), *const theirs = kernels->Find(".compute_registers"), *const map = s->Find(".user_data_reg_map");
	Value *const shared = s->Find(".lds_size"), *const needed = from->Find(".lds_size"), *const entry = s->Find(".entry_point_symbol");
	if (!registers || registers->kind != Value::Kind::Map || !theirs || !map || map->kind != Value::Kind::Array || map->items.size() < 16u || !shared ||
		shared->kind != Value::Kind::Number || !needed || !entry || entry->kind != Value::Kind::Text)
		return "metadata_unknown";
	if (shared->number < needed->number)
		return "shared_memory";
	const std::string called = entry->bytes;
	// Older drivers had the registers by number, with the code's settings among them
	if (Value* const numbered = p->Find(".registers"); numbered && numbered->kind == Value::Kind::Map)
	{
		for (const uint64_t settings : { 0x2E12ull, 0x2E13ull, 0x2E28ull }) // COMPUTE_PGM_RSRC1 to 3
			if (numbered->Find(settings))
				return "metadata_old";
		auto& items = numbered->items;
		for (size_t i = 0u; i + 1u < items.size();)
			items[i].kind == Value::Kind::Number && items[i].number >= 0x2E40u && items[i].number < 0x2E50u ? void(items.erase(items.begin() + static_cast<ptrdiff_t>(i), items.begin() + static_cast<ptrdiff_t>(i) + 2)) :
																											   void(i += 2u);
		for (const auto& [at, what] : { std::pair{ 2u, places.read }, { 5u, places.written }, { 6u, kSpillTable } })
			items.push_back(Value::Of(0x2E40u + at)), items.push_back(Value::Of(what));
	}

	// The kernel's first table is in s2, its fourth in s5 and the address of the constants in s6 (BuildAcoUNet.py, metadata)
	for (size_t i = 0u; i < map->items.size(); ++i)
		map->items[i] = Value::Of(i == 2u ? places.read : i == 5u ? places.written : i == 6u ? kSpillTable : kNone);
	p->Set(".spill_threshold", Value::Of(places.push));
	p->Set(".user_data_limit", Value::Of(places.Limit()));
	s = d.Stage();
	for (const char* const name : { ".sgpr_count", ".vgpr_count", ".float_mode", ".fp16_overflow", ".ieee_mode", ".wgp_mode", ".mem_ordered", ".forward_progress", ".user_sgprs",
			 ".excp_en", ".scratch_en", ".scratch_memory_size", ".trap_present", ".wavefront_size", ".uses_uavs", ".writes_uavs" })
		if (const Value* const v = from->Find(name))
			s->Set(name, *v);
	for (const char* const name : { ".vgpr_count_max", ".shared_vgpr_cnt", ".dynamic_vgpr_saved_count" }) // only where the driver knows them
		if (const Value* const v = from->Find(name); v && s->Find(name))
			s->Set(name, *v);
	registers = p->Find(".compute_registers");
	for (const char* const name : { ".tidig_comp_cnt", ".tgid_x_en", ".tgid_y_en", ".tgid_z_en", ".tg_size_en" })
		if (const Value* const v = theirs->Find(name))
			registers->Set(name, *v);

	std::vector<uint8_t> code(k.code.begin(), k.code.end());
	if (!Prologue(code, places))
		return "kernel_start";
	made = Save(d.flags, code, d.notes, d.metadata, called);
	return nullptr;
}

// The chip that the driver compiles for. The card's number can be another one's, where a game is told so. None: no kernels for it
constexpr Chip ChipOfMachine(uint8_t machine) noexcept
{
	switch (machine)
	{
	case 0x41u: return { machine, Family::Rdna3, "gfx1100" };
	case 0x46u: return { machine, Family::Rdna3, "gfx1101" };
	case 0x47u: return { machine, Family::Rdna3, "gfx1102" };
	case 0x44u: return { machine, Family::Rdna3, "gfx1103" };
	case 0x43u: return { machine, Family::Rdna3, "gfx1150" };
	case 0x4Au: return { machine, Family::Rdna3, "gfx1151" };
	case 0x55u: return { machine, Family::Rdna3, "gfx1152" };
	case 0x58u: return { machine, Family::Rdna3, "gfx1153" };
	case 0x48u: return { machine, Family::Rdna4, "gfx1200" };
	case 0x4Eu: return { machine, Family::Rdna4, "gfx1201" };
	default: return {};
	}
}

} // namespace xefg_aco::pal
