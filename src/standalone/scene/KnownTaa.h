#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Direct3D 11 games whose temporal anti-aliasing is known by its shader. The scene feed (third_party/scene_feed) finds that pass by what it
// reads and writes, which leaves out one that writes its history beside the picture, and it can't tell which way round a game stores its camera's
// offset. For a game in this table both are certain, so super resolution can take the pass's place (GameTaa=0 in the ini). A game with another
// version of the shader isn't recognized, and goes the usual way.
//
// The numbers are facts about the games. They can be looked up in the source of Luma Framework (github.com/Filoppi/Luma-Framework), which does the same
// for these games; none of its code is here. Games are left out where the pass doesn't get the motion vectors that the game draws, but
// encoded ones or none (Kingdom Come, Far Cry 5, Final Fantasy XV, Mafia III), runs from a deferred context (Dishonored 2) or has no camera offset
// (Monster Hunter World). None of them has been tried in its game with this.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace known_taa
{
struct Pass
{
	uint32_t shader;   // the CRC-32 of its bytecode
	bool compute;      // or a pixel shader
	uint8_t picture;   // the slot of the texture with this frame's picture
	uint8_t output;    // the slot of the render target or the unordered-access view with the result. Others are the pass's own history
	int8_t buffer;     // the constant buffer with the camera's offset, -1 where it isn't one of the pass's
	uint16_t at;       // the offset's first float in it
	const char* unit;  // what it is stored in: "pixels", "half_pixels", "uv" or "clip"
	// 1 or -1: times the stored offset it is how the picture moved, +x to the right and +y down, as an upscaler is told it
	int8_t signX, signY;
	const char* game;
};

inline constexpr Pass kPasses[] = {
	{ 0x61CC29E6u, false, 0u, 1u, 2, 4u, "uv", 1, -1, "Fallout 4" },
	{ 0x8D06D556u, false, 1u, 0u, 0, 124u, "half_pixels", -1, 1, "Middle-earth: Shadow of War" },
	{ 0x84EF14EDu, true, 1u, 0u, -1, 0u, "clip", -1, 1, "Deus Ex: Mankind Divided" },
	{ 0xF529F5BEu, true, 1u, 1u, -1, 0u, "clip", -1, 1, "Mortal Kombat 11" },
	{ 0xA5BFCBC9u, true, 1u, 1u, -1, 0u, "clip", -1, 1, "Mortal Kombat 11" },
};

// Slots that the feed looks at (kDumpSlots, kDumpFloats, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT)
constexpr uint32_t kBuffers = 4u, kFloats = 1024u, kOutputs = 8u, kPictures = 16u;

inline uint32_t Crc32(const void* data, size_t size) noexcept
{
	struct Table
	{
		uint32_t of[256];
		constexpr Table() : of{}
		{
			for (uint32_t i = 0; i < 256u; ++i)
			{
				uint32_t c = i;
				for (int bit = 0; bit < 8; ++bit)
					c = (c & 1u) != 0u ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
				of[i] = c;
			}
		}
	};
	static constexpr Table table;
	uint32_t crc = ~0u;
	const auto* const bytes = static_cast<const uint8_t*>(data);
	for (size_t i = 0; i < size; ++i)
		crc = (crc >> 8u) ^ table.of[(crc ^ bytes[i]) & 255u];
	return ~crc;
}

// KnownTaa in the ini's section [SceneFeed]: one more game, for trying it before it is in the table. As in
// ps,61cc29e6,0,1,2,4,uv,1,-1 (the order of Pass, and the shader's number is in the log's lines about full-screen passes)
inline bool Read(const char* text, Pass& out) noexcept
{
	char field[9][12]{};
	size_t n = 0, at = 0;
	for (const char* c = text ? text : ""; *c; ++c)
		if (*c == ',')
		{
			if (++n == 9u)
				return false;
			at = 0;
		}
		else if (at + 1u < sizeof(field[0]))
			field[n][at++] = *c;
		else
			return false;
	bool numbers = n == 8u;
	const auto number = [&](size_t i, int base, long long least, long long most) {
		char* end = nullptr;
		const long long v = std::strtoll(field[i], &end, base);
		numbers = numbers && end != field[i] && *end == 0 && v >= least && v <= most;
		return v;
	};
	const bool compute = !std::strcmp(field[0], "cs");
	const long long shader = number(1, 16, 1, 0xFFFFFFFFll), picture = number(2, 10, 0, kPictures - 1), output = number(3, 10, 0, kOutputs - 1),
		buffer = number(4, 10, -1, kBuffers - 1), first = number(5, 10, 0, kFloats - 2), signX = number(7, 10, -1, 1), signY = number(8, 10, -1, 1);
	if (!numbers || (!compute && std::strcmp(field[0], "ps") != 0) || signX == 0 || signY == 0)
		return false;
	for (const char* unit : { "pixels", "half_pixels", "uv", "clip" })
		if (!std::strcmp(field[6], unit))
		{
			out = { static_cast<uint32_t>(shader), compute, static_cast<uint8_t>(picture), static_cast<uint8_t>(output), static_cast<int8_t>(buffer), static_cast<uint16_t>(first),
				unit, static_cast<int8_t>(signX), static_cast<int8_t>(signY), "the ini's KnownTaa" };
			return true;
		}
	return false;
}

// Set once, before the feed looks at the game's first shader
inline Pass gAdded{};
inline void Add(const char* text) noexcept
{
	Pass read{};
	gAdded = Read(text, read) ? read : Pass{};
}

inline const Pass* Find(uint32_t shader, bool compute) noexcept
{
	if (shader == 0u)
		return nullptr;
	if (gAdded.shader == shader && gAdded.compute == compute)
		return &gAdded;
	for (const Pass& p : kPasses)
		if (p.shader == shader && p.compute == compute)
			return &p;
	return nullptr;
}

// Whether the pass is drawing the scene now and not, say, a smaller picture for a menu: which of the textures it reads is this frame's picture,
// of the size of the scene's motion vectors, and which of those that it writes is the result. `picture` and `output` are what is bound at the slots
template <class Reads, class Writes>
bool Fits(uintptr_t picture, uintptr_t output, const Reads* reads, uint32_t readCount, const Writes* writes, uint32_t writeCount, uint32_t width, uint32_t height, int& read, int& write) noexcept
{
	read = write = -1;
	for (uint32_t i = 0; i < readCount; ++i)
		if (picture && reads[i].id == picture && reads[i].width == width && reads[i].height == height && !reads[i].vectors)
			read = static_cast<int>(i);
	for (uint32_t i = 0; i < writeCount; ++i)
		if (output && writes[i].id == output && output != picture && writes[i].width >= width && writes[i].height >= height)
			write = static_cast<int>(i);
	return read >= 0 && write >= 0;
}
} // namespace known_taa
