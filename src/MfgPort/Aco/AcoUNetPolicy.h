#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Model 16's fusion U-Net on kernels that ACO, Mesa's compiler, has made for RDNA 3, 3.5 and 4: which kernel runs a layer, what it is given, the file that
// the kernels come in, and whether they write what the ordinary ones do. No Windows and no Direct3D here: AcoUNetD3d12.h hands them to AMD's driver,
// tests/aco runs all of this on Linux.
//
// The kernels (kernels/*.comp), their arguments, which one runs where and how many groups are Overclockers' (XeFG-Native-ACO v14-preview, GPL-3.0),
// by way of Valarck's builds (src/aco/Overclockers.h, src/aco/Check.h, GPL-3.0). They read and write the tensors and the weights that
// MfgUNetChainRuntime.h has: 16 channels of a pixel next to each other, a pixel of zeros around. See NOTICE.md.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <span>

namespace xefg_aco
{

inline constexpr uint32_t kSteps = 12u, kLastStep = kSteps - 1u;

// How a wave holds a matrix, which the kernels are written for. RDNA 3.5 does as RDNA 3
enum class Family : uint8_t { None, Rdna3, Rdna4, Rdna2 }; // RDNA 2 has no matrix cores, and other kernels (AcoRdna2Policy.h)

struct Chip
{
	uint8_t machine = 0u; // in the header of a kernel's ELF. 0: none runs on this card
	Family family = Family::None;
	const char* name = "none";

	// The last word of a raw buffer's descriptor. GFX11 has no RESOURCE_LEVEL. GFX12: COMPRESSION_EN without WRITE_COMPRESS_ENABLE, right whether the
	// driver compresses a buffer's memory or not
	constexpr uint32_t Format() const noexcept { return family == Family::Rdna3 ? 0x30016FACu : family == Family::Rdna2 ? 0x31016FACu : 0x32016FACu; }
	constexpr explicit operator bool() const noexcept { return machine != 0u; }
};

// Only by the card's own number, never by its name. Which number is which chip: pci.ids and Mesa. The machines: LLVM's EF_AMDGPU_MACH_AMDGCN_*
constexpr Chip ChipOf(uint32_t vendor, uint32_t device) noexcept
{
	if (vendor != 0x1002u)
		return {};
	switch (device)
	{
	case 0x7448u: case 0x7449u: case 0x744au: case 0x744bu: case 0x744cu: case 0x745eu: return { 0x41u, Family::Rdna3, "gfx1100" };
	case 0x7460u: case 0x7461u: case 0x7470u: case 0x747eu: return { 0x46u, Family::Rdna3, "gfx1101" };
	case 0x73f0u: case 0x7480u: case 0x7481u: case 0x7483u: case 0x7487u: case 0x7489u: case 0x748bu: case 0x7499u: case 0x749fu: return { 0x47u, Family::Rdna3, "gfx1102" };
	case 0x15bfu: case 0x15c8u: case 0x1900u: case 0x1901u: return { 0x44u, Family::Rdna3, "gfx1103" };
	// RDNA 3.5: Strix (880M, 890M), Strix Halo (8040S to 8060S), Krackan (840M, 860M), Krackan 2 (820M, 840M)
	case 0x150eu: return { 0x43u, Family::Rdna3, "gfx1150" };
	case 0x1586u: return { 0x4au, Family::Rdna3, "gfx1151" };
	case 0x1114u: return { 0x55u, Family::Rdna3, "gfx1152" };
	case 0x1902u: return { 0x58u, Family::Rdna3, "gfx1153" };
	default: break;
	}
	if (device >= 0x7590u && device <= 0x759fu)
		return { 0x48u, Family::Rdna4, "gfx1200" };
	if (device >= 0x7550u && device <= 0x755fu)
		return { 0x4eu, Family::Rdna4, "gfx1201" };
	return {};
}

// What else a driver may take a chip's kernel as: an older one can know only the first chip of a line, whose instructions are the same. The code stays the one that
// was made for the chip. 0: nothing more
constexpr std::array<uint8_t, 2> AlsoTakenAs(uint8_t machine) noexcept
{
	switch (machine)
	{
	case 0x48u: return { 0x4eu };        // Navi 44 as Navi 48
	case 0x4au: return { 0x43u };        // Strix Halo as Strix
	case 0x55u: return { 0x43u };        // Krackan as Strix
	case 0x58u: return { 0x55u, 0x43u }; // Krackan 2 as Krackan, or as Strix
	default: return {};
	}
}

// tools/aco/BuildAcoUNet.py has the same order
enum class Kernel : uint8_t
{
	Pool0Parity, Pool1Direct, Pool2Direct, Pool3Direct, // RDNA 4 up to 1440p, as TailRows
	Pool0, Pool1, Pool2, Pool3, Conv4, Up5, Conv6, Up7, Conv8, Up9, Conv10,
	TailRows, TailInterior,
	TailCompose, // step 11 and the composition in one (ComposePass)
	Pool1Sweep, Conv10Sweep, // steps 1 and 10 row by row (SweepOf)
	Count
};
inline constexpr size_t kKernels = static_cast<size_t>(Kernel::Count);

// width: of the U-Net's input, 1280 at 1440p
constexpr Kernel KernelOf(Family family, uint32_t step, uint32_t width) noexcept
{
	constexpr Kernel large[kSteps]{ Kernel::Pool0, Kernel::Pool1, Kernel::Pool2, Kernel::Pool3, Kernel::Conv4, Kernel::Up5, Kernel::Conv6, Kernel::Up7,
		Kernel::Conv8, Kernel::Up9, Kernel::Conv10, Kernel::TailInterior };
	const bool narrow = family == Family::Rdna4 && width <= 1280u;
	return narrow && step == kLastStep ? Kernel::TailRows : narrow && step < 4u ? static_cast<Kernel>(step) : large[step < kSteps ? step : 0u];
}

// Another kernel for a step, which walks down the picture with its weights in registers and reads each row of it once. Faster where the memory is what a card
// waits for, and where the picture is large enough: each of its waves has SweepRows rows to do. Count: the step has none
constexpr Kernel SweepOf(uint32_t step) noexcept { return step == 1u ? Kernel::Pool1Sweep : step == 10u ? Kernel::Conv10Sweep : Kernel::Count; }
constexpr uint32_t SweepRows(uint32_t step) noexcept { return step < 4u ? 8u : 16u; } // as tools/aco/BuildAcoUNet.py builds them
inline constexpr std::array<uint32_t, 2> kSwept{ 1u, 10u };

// ---- What a kernel is given -----------------------------------------------------------------------------------------------------------------

struct Memory
{
	uint64_t va = 0u, bytes = 0u; // from there to the buffer's end
};
struct Tensor
{
	Memory memory;
	uint32_t width = 0u, height = 0u, channels = 0u, padded = 0u, rows = 0u;
};

// 48 root constants, of which the last 32 are the descriptors of eight buffers. What isn't a buffer comes through four tables: 1 to 3 have a texture
// each to read, 4 has the one to write
struct Pass
{
	Kernel kernel = Kernel::Count;
	uint32_t words[48]{};
	uint32_t used = 16u, x = 0u, y = 0u, z = 1u;
	bool valid = true;

	void Buffer(uint32_t slot, const Chip& chip, const Memory& m) noexcept
	{
		valid = valid && slot < 8u && m.va != 0u && (m.va >> 48u) == 0u && (m.va & 3u) == 0u && m.bytes != 0u;
		if (slot >= 8u)
			return;
		uint32_t* const d = words + 16u + 4u * slot;
		d[0] = static_cast<uint32_t>(m.va);
		d[1] = static_cast<uint32_t>(m.va >> 32u);
		d[2] = static_cast<uint32_t>((std::min<uint64_t>)(m.bytes, UINT32_MAX & ~3u));
		d[3] = chip.Format();
		used = (std::max)(used, 16u + 4u * (slot + 1u));
	}
	bool Valid() const noexcept
	{
		return valid && kernel != Kernel::Count && x != 0u && y != 0u && z != 0u && x <= 65535u && y <= 65535u && z <= 65535u;
	}
};

constexpr uint32_t Over(uint32_t n, uint32_t by) noexcept { return (n + by - 1u) / by; }

inline Pass Make(Kernel kernel, const Chip& chip, std::initializer_list<uint32_t> constants, std::initializer_list<Memory> buffers, uint32_t x, uint32_t y, uint32_t z) noexcept
{
	Pass p;
	p.kernel = kernel;
	std::copy(constants.begin(), constants.end(), p.words);
	uint32_t slot = 0u;
	for (const Memory& b : buffers)
		p.Buffer(slot++, chip, b);
	p.x = x, p.y = y, p.z = z;
	return p;
}

// Steps 0 to 10. in: what the step before made, null for step 0, whose input is XeFG's texture in table 1. skip: of the steps that enlarge, which put the
// two together themselves. width, height: of the U-Net's input
inline Pass StepPass(const Chip& chip, uint32_t step, uint32_t width, uint32_t height, const Tensor* in, const Tensor* skip, const Tensor& out,
	const Memory& weights, const Memory& params, bool sweep = false) noexcept
{
	const bool pool = step < 4u;
	sweep = sweep && SweepOf(step) != Kernel::Count;
	// Output channels of a wave, waves side by side for more of them, rows of a group
	const uint32_t channels = step == 2u || step == 3u ? 32u : 16u, waves = std::clamp(out.channels / channels, 1u, 4u);
	Pass p = Make(sweep ? SweepOf(step) : KernelOf(chip.family, step, width), chip,
		{ out.width, out.height, out.padded, out.rows, in ? in->width : width, in ? in->height : height, in ? in->padded : 0u, in ? in->rows : 0u,
			skip ? skip->padded : 0u, skip ? skip->rows : 0u, 0u, 0u },
		{ weights, params, out.memory }, Over(out.width, 16u), Over(out.height, (sweep ? 4u * SweepRows(step) : pool ? 4u : 16u) / waves), out.channels / (channels * waves));
	if (in)
		p.Buffer(3u, chip, in->memory);
	if (skip)
	{
		p.Buffer(4u, chip, skip->memory);
		p.Buffer(5u, chip, in ? in->memory : skip->memory); // where they can note down what they put together. Not written with word 10 at 0
	}
	p.valid = p.valid && step < kLastStep && (in != nullptr) == (step != 0u) && (skip != nullptr) == (step == 5u || step == 7u || step == 9u);
	return p;
}

// Step 11. Tables 1 and 4: XeFG's texture that it adds and the one it writes, of width x height
inline Pass LastPass(const Chip& chip, uint32_t inputWidth, uint32_t width, uint32_t height, const Tensor& in, const Memory& weights, const Memory& params) noexcept
{
	return Make(KernelOf(chip.family, kLastStep, inputWidth), chip, { width, height, in.padded, 0u }, { in.memory, weights, params, in.memory }, Over(width, 32u), Over(height, 16u), 1u);
}

// ---- Step 11 and the composition in one ------------------------------------------------------------------------------------------------------

// It writes the picture itself, without the network's output texture in between. After UNetCompose of Valarck's src/aco/Overclockers.h. The root signature is
// another one: the same 48 constants, then six tables with one texture each: what step 11 adds, the picture to write, the older frame, the newer one, the motion
// vectors and the threshold texture
inline constexpr uint32_t kComposeTables = 6u, kComposeWritten = 1u, kComposeWords = 44u;

// Where the composition's buffers are
struct ComposeMemory
{
	uint64_t flow = 0u, map0 = 0u, map1 = 0u; // DeltaFlowMap.hlsl's and DeltaMotionMap.hlsl's
	uint64_t weights = 0u, scales = 0u, biases = 0u; // XeFG's t5, t6 and t7
};

// width, height: of the network's output. numbers: the constants of D12ComposeQuads for model 16 (OpticalD3d12Policy.h, PackD3d12ComposeMapCbv), whose picture this
// makes. Not valid where it can't
inline Pass ComposePass(uint32_t width, uint32_t height, const Tensor& in, const Memory& weights, const Memory& params, const uint32_t (&numbers)[64], const ComposeMemory& m) noexcept
{
	constexpr uint32_t kTurn = 56u, kEdge = 58u;
	Pass p;
	p.kernel = Kernel::TailCompose;
	const auto address = [&](uint32_t at, uint64_t va, uint64_t align) noexcept {
		p.valid = p.valid && va != 0u && (va >> 48u) == 0u && va % align == 0u;
		p.words[at] = static_cast<uint32_t>(va);
		p.words[at + 1u] = static_cast<uint32_t>(va >> 32u);
	};
	const uint32_t fullW = numbers[12], fullH = numbers[13];
	address(0u, in.memory.va, 16u);
	address(2u, weights.va, 4u);
	address(4u, params.va, 4u);
	p.words[6] = in.padded;
	p.words[7] = numbers[kEdge];
	p.words[8] = width, p.words[9] = height;
	p.words[10] = fullW, p.words[11] = fullH;
	address(12u, m.flow, 8u);
	address(14u, m.map0, 4u);
	address(16u, m.map1, 8u);
	address(18u, m.weights, 16u);
	address(20u, m.scales, 4u);
	address(22u, m.biases, 4u);
	std::copy_n(numbers + 20, 4, p.words + 24);       // inverse
	p.words[28] = numbers[27];                        // the time
	p.words[29] = numbers[kTurn];
	p.words[30] = numbers[28] + 1u, p.words[31] = numbers[29] + 1u; // the flow's cells
	std::copy_n(numbers + 34, 2, p.words + 32);       // 1 / the size
	std::copy_n(numbers + 38, 2, p.words + 34);       // cells.zw
	std::copy_n(numbers + 40, 8, p.words + 36);       // motionScale, motionOrigin
	p.used = kComposeWords;
	p.x = Over(width, 16u), p.y = Over(height, 8u);

	const auto is = [&](uint32_t at, uint32_t value) noexcept {
		const float f = static_cast<float>(value);
		uint32_t bits;
		std::memcpy(&bits, &f, sizeof(bits));
		return numbers[at] == bits;
	};
	p.valid = p.valid && fullW != 0u && fullH != 0u && width == Over(fullW, 2u) && height == Over(fullH, 2u) && in.width == Over(width, 2u) && in.height == Over(height, 2u) &&
		numbers[6] == 0u && numbers[7] == 0u && numbers[8] == 0u && numbers[9] == 0u && // the frames and the picture from their first pixels on
		(numbers[14] < 2u || numbers[14] > 5u) && numbers[15] == 0u &&                  // no interface of the game's, no debug squares
		p.words[30] >= 2u && p.words[31] >= 1u && (numbers[30] & 0xffffu) == p.words[30] && (numbers[29] & 0xffff0000u) == 0u && // the flow has no gap between its rows
		is(24u, fullW) && is(25u, fullH) && numbers[32] == fullW && numbers[33] == fullH && is(48u, fullW) && is(49u, fullH) && is(36u, numbers[46]) && is(37u, numbers[47]) &&
		numbers[46] != 0u && numbers[47] != 0u;
	return p;
}

// Whether the picture is the ordinary one: a piece of both, 10 or 8 bits a color, whose fourth one isn't compared. The kernel works in halves and leaves the colors
// out that have a share of less than 1 of 2048, so that some are a little apart. After Valarck's CollectComposeCheck
struct Likeness
{
	uint64_t pixels = 0u, apart = 0u; // apart: by more than kNear of 1023
	uint32_t furthest = 0u, least = 1023u, most = 0u; // of 1023. The colors of the ordinary picture are between the last two
	static constexpr uint32_t kNear = 5u;
	bool Fine() const noexcept { return pixels != 0u && apart * 200u <= pixels; } // half a percent of the pixels
	bool Says() const noexcept { return most >= least + 64u; } // an empty one says nothing
};
inline Likeness Alike(const uint32_t* ordinary, const uint32_t* one, size_t pixels, bool tenBits) noexcept
{
	Likeness l;
	const uint32_t bits = tenBits ? 10u : 8u, mask = (1u << bits) - 1u;
	for (size_t i = 0u; i < pixels; ++i)
	{
		uint32_t off = 0u;
		for (uint32_t c = 0u; c < 3u; ++c)
		{
			const uint32_t a = (ordinary[i] >> (c * bits) & mask) * 1023u / mask, b = (one[i] >> (c * bits) & mask) * 1023u / mask;
			off = (std::max)(off, a > b ? a - b : b - a);
			l.least = (std::min)(l.least, a), l.most = (std::max)(l.most, a);
		}
		++l.pixels;
		l.apart += off > Likeness::kNear;
		l.furthest = (std::max)(l.furthest, off);
	}
	return l;
}

// ---- The file with the kernels --------------------------------------------------------------------------------------------------------------

// Made by tools/aco/BuildAcoUNet.py: this head, its entries, then the ELF files. An ELF is there once for chips whose code is the same. All numbers are
// little-endian
struct PackHead
{
	char magic[8];       // "XEMFGACO"
	uint32_t version, entries;
	uint8_t sha256[32];  // of all that follows
};
struct PackEntry
{
	uint8_t kernel, machine;
	uint16_t threads;    // of a group
	uint32_t at, bytes;  // from the file's start
};
static_assert(sizeof(PackHead) == 48u && sizeof(PackEntry) == 12u);
inline constexpr uint32_t kPackVersion = 1u;
inline constexpr size_t kMostPack = 4u * 1024u * 1024u;

class Pack
{
public:
	// What the caller checks against the head's sum
	static std::span<const uint8_t> Summed(std::span<const uint8_t> file) noexcept { return file.size() > sizeof(PackHead) ? file.subspan(sizeof(PackHead)) : std::span<const uint8_t>{}; }
	static bool Head(std::span<const uint8_t> file, PackHead& head) noexcept
	{
		if (file.size() < sizeof(head) || file.size() > kMostPack)
			return false;
		std::memcpy(&head, file.data(), sizeof(head));
		return std::memcmp(head.magic, "XEMFGACO", 8u) == 0 && head.version == kPackVersion && head.entries != 0u &&
			head.entries <= (file.size() - sizeof(head)) / sizeof(PackEntry);
	}

	// file stays the caller's, and has to be there for as long as this is used
	bool Open(std::span<const uint8_t> file, size_t kernels = kKernels) noexcept
	{
		PackHead head;
		file_ = {};
		if (!Head(file, head))
			return false;
		for (uint32_t i = 0u; i < head.entries; ++i)
		{
			const PackEntry e = At(file, i);
			if (e.kernel >= kernels || e.threads == 0u || e.at % 8u != 0u || e.at > file.size() || e.bytes > file.size() - e.at || e.bytes < 64u ||
				std::memcmp(file.data() + e.at, "\177ELF\2\1\1\101", 8u) != 0) // 64 bits, for AMD's PAL
				return false;
		}
		file_ = file;
		entries_ = head.entries;
		return true;
	}

	struct Object
	{
		std::span<const uint8_t> elf;
		uint32_t threads = 0u;
	};
	static constexpr size_t kMachineAt = 48u; // in the ELF: has to be set to the card's, as another one's code can be the same
	Object Find(Kernel kernel, uint8_t machine) const noexcept { return Find(static_cast<size_t>(kernel), machine); }
	Object Find(size_t kernel, uint8_t machine) const noexcept
	{
		for (uint32_t i = 0u; i < entries_; ++i)
			if (const PackEntry e = At(file_, i); e.kernel == kernel && e.machine == machine)
				return { file_.subspan(e.at, e.bytes), e.threads };
		return {};
	}
	// Whether a card of this family has all that the U-Net could need
	bool Complete(const Chip& chip) const noexcept
	{
		for (const uint32_t width : { 1280u, 1920u })
			for (uint32_t step = 0u; step < kSteps; ++step)
				if (Find(KernelOf(chip.family, step, width), chip.machine).elf.empty())
					return false;
		return chip.machine != 0u;
	}

private:
	static PackEntry At(std::span<const uint8_t> file, uint32_t i) noexcept
	{
		PackEntry e;
		std::memcpy(&e, file.data() + sizeof(PackHead) + i * sizeof(e), sizeof(e));
		return e;
	}
	std::span<const uint8_t> file_;
	uint32_t entries_ = 0u;
};

// ---- Whether they write the same ------------------------------------------------------------------------------------------------------------

// The driver takes a kernel without looking into it. One that gets its arguments in other registers than it expects ends without a word or writes something
// else, and by its time alone it would be taken for the fastest. So each step's output is compared with the ordinary kernel's, on the game's own pictures
// and piece by piece on the CPU, before any of it is shown. While the kernels are in use a step is compared again now and then.
//
// The step's ordinary kernel first fills the buffer that ACO's writes into with kUnwritten, so that what isn't written is seen.
inline constexpr uint8_t kUnwritten = 85u;

struct Shape // of what is compared: lines of padded pixels with 16 bytes each
{
	uint32_t width = 0u, height = 0u, blocks = 0u, padded = 0u, rows = 0u;
	uint32_t halo = 1u; // pixels before the first of a line, and lines above. Both leave them alone
	constexpr uint32_t Lines() const noexcept { return blocks * rows; }
	constexpr uint64_t LineBytes() const noexcept { return uint64_t(padded) * 16u; }
};
inline constexpr Shape ShapeOf(const Tensor& t) noexcept { return { t.width, t.height, t.channels / 16u, t.padded, t.rows, 1u }; }
inline constexpr Shape ShapeOfPicture(uint32_t width, uint32_t height) noexcept { return { width, height, 1u, width, height, 0u }; }

struct Window
{
	uint32_t line = 0u, lines = 0u;
	uint64_t offset = 0u, bytes = 0u;
};

struct Found
{
	uint64_t bytes = 0u, wrong = 0u, close = 0u;     // close: 1 apart
	uint64_t outside = 0u;                           // bytes that differ where neither has to write
	uint64_t pixels = 0u, missing = 0u, varied = 0u; // missing: not written. varied: another one than the pixel before it
	uint32_t x = 0u, y = 0u, channel = 0u;           // the first difference
	int ordinary = 0, aco = 0;

	// The scales are floats, and a compiler may round a product and a sum once or twice: 1 byte of 256 may be 1 apart
	bool Fine() const noexcept { return wrong == 0u && outside == 0u && close * 256u <= bytes; }
};

inline Found Compare(const uint8_t* ordinary, const uint8_t* aco, const Shape& s, const Window& w) noexcept
{
	Found f;
	const size_t line = static_cast<size_t>(s.LineBytes());
	uint8_t unwritten[16];
	std::memset(unwritten, kUnwritten, sizeof(unwritten));
	for (uint32_t l = 0u; l < w.lines; ++l, ordinary += line, aco += line)
	{
		const uint32_t at = w.line + l, row = at % s.rows;
		const bool live = row >= s.halo && row - s.halo < s.height;
		const bool same = std::memcmp(ordinary, aco, line) == 0;
		const uint8_t* const a = ordinary + s.halo * 16u;
		if (live)
		{
			f.pixels += s.width;
			f.bytes += uint64_t(s.width) * 16u;
			for (uint32_t x = 1u; x < s.width; ++x)
				f.varied += std::memcmp(a + x * 16u, a + (x - 1u) * 16u, 16u) != 0;
		}
		if (same)
			continue;
		for (uint32_t x = 0u; x < s.padded; ++x)
		{
			const uint8_t *const p = ordinary + x * 16u, *const q = aco + x * 16u;
			if (std::memcmp(p, q, 16u) == 0)
				continue;
			const bool inside = live && x >= s.halo && x - s.halo < s.width;
			f.missing += inside && std::memcmp(q, unwritten, 16u) == 0;
			for (uint32_t c = 0u; c < 16u; ++c)
			{
				if (p[c] == q[c])
					continue;
				const int want = static_cast<int8_t>(p[c]), got = static_cast<int8_t>(q[c]);
				if (f.wrong + f.close + f.outside == 0u)
					f.x = x - s.halo, f.y = row - s.halo, f.channel = at / s.rows * 16u + c, f.ordinary = want, f.aco = got;
				++(!inside ? f.outside : std::abs(want - got) == 1 ? f.close : f.wrong);
			}
		}
	}
	return f;
}

// Which piece is compared next, at one size of the U-Net. The first round goes over every byte of every step, and any after it takes one at random
class Check
{
public:
	static constexpr uint32_t kPiece = 512u * 1024u;  // bytes
	static constexpr uint32_t kPause = 60u;           // pictures until there may be more to see
	static constexpr uint32_t kOften = 48u, kRarely = 256u, kTrusted = 64u; // pictures from one piece to the next while they are in use, and right ones until it's rarely

	// first, last: the steps that ACO's kernels run
	void Begin(uint32_t first, uint32_t last) noexcept
	{
		*this = {};
		first_ = step_ = first;
		last_ = last;
	}

	bool Passed() const noexcept { return passed_; }
	uint32_t Step() const noexcept { return step_; }
	uint32_t Done() const noexcept { return passed_ ? last_ + 1u - first_ : step_ - first_; }
	uint32_t Of() const noexcept { return last_ + 1u - first_; }
	uint32_t Watched() const noexcept { return watched_; }

	// Once a picture, when no piece is on its way. False: none in this one
	bool Due(bool inUse) noexcept
	{
		if (!passed_)
			return pause_ == 0u || --pause_ == 0u;
		if (!inUse || ++since_ < (doubted_ ? 1u : watched_ < kTrusted ? kOften : kRarely))
			return false;
		since_ = 0u;
		if (!doubted_)
			step_ = first_ + Random() % Of();
		return true;
	}

	Window Next(const Shape& s) noexcept
	{
		const uint32_t lines = (std::min)((std::max)(static_cast<uint32_t>(kPiece / s.LineBytes()), 1u), s.Lines());
		if (passed_ && !doubted_)
			line_ = Random() % (s.Lines() - lines + 1u);
		line_ = (std::min)(line_, s.Lines() - 1u);
		const uint32_t fit = (std::min)(lines, s.Lines() - line_);
		return { line_, fit, line_ * s.LineBytes(), fit * s.LineBytes() };
	}

	enum class Answer : uint8_t { Fine, Again, Wrong };
	Answer Read(const Found& found, const Shape& s, const Window& w) noexcept
	{
		if (!found.Fine())
		{
			// Twice, on other pictures. What was shown while in use was wrong already, so there the second one ever is enough
			if (doubted_ || ++faults_ > (passed_ ? 1u : 3u))
				return Answer::Wrong;
			doubted_ = true;
			return Answer::Again;
		}
		doubted_ = false;
		if (passed_)
		{
			++watched_;
			return Answer::Fine;
		}
		pixels_ += found.pixels;
		varied_ += found.varied;
		line_ = w.line + w.lines;
		if (line_ < s.Lines())
			return Answer::Fine;
		line_ = 0u;
		if (++step_ <= last_)
			return Answer::Fine;
		step_ = first_;
		if (varied_ * 16u < pixels_) // an empty picture, as while the game loads, only shows that something is written
		{
			pixels_ = varied_ = 0u;
			pause_ = kPause;
			return Answer::Fine;
		}
		passed_ = true;
		faults_ = 0u;
		return Answer::Fine;
	}

private:
	uint32_t Random() noexcept
	{
		seed_ = seed_ * 1664525u + 1013904223u;
		return seed_ >> 8u;
	}

	uint64_t pixels_ = 0u, varied_ = 0u;
	uint32_t first_ = 0u, last_ = kLastStep, step_ = 0u, line_ = 0u, pause_ = 0u, faults_ = 0u, since_ = 0u, watched_ = 0u, seed_ = 1u;
	bool doubted_ = false, passed_ = false;
};

} // namespace xefg_aco
