#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pictures of games from before Direct3D 9, as 4 bytes a pixel (blue, green, red, opaque): 24 bits, or 16 with 5 or 6 a channel.

#include <cstdint>
#include <cstring>

namespace xemfg_standalone
{

enum class OldPixels : uint32_t
{
	None,
	Bits32,  // the same, but what it has for alpha
	Bits24,
	Bits565,
	Bits555,
};

constexpr uint32_t BytesOf(OldPixels p) noexcept { return p == OldPixels::Bits32 ? 4u : p == OldPixels::Bits24 ? 3u : p == OldPixels::None ? 0u : 2u; }

// One row. 5 and 6 bits go to all of 0 to 255, as a display shows them
inline void Widen(OldPixels pixels, const void* from, uint32_t* to, uint32_t count) noexcept
{
	const auto* const b = static_cast<const uint8_t*>(from);
	switch (pixels)
	{
	case OldPixels::Bits32:
		for (uint32_t x = 0u; x < count; ++x)
		{
			uint32_t v;
			std::memcpy(&v, b + x * 4u, 4u);
			to[x] = v | 0xFF000000u;
		}
		break;
	case OldPixels::Bits24:
		for (uint32_t x = 0u; x < count; ++x)
			to[x] = b[x * 3u] | static_cast<uint32_t>(b[x * 3u + 1u]) << 8u | static_cast<uint32_t>(b[x * 3u + 2u]) << 16u | 0xFF000000u;
		break;
	case OldPixels::Bits565:
		for (uint32_t x = 0u; x < count; ++x)
		{
			const uint32_t v = b[x * 2u] | static_cast<uint32_t>(b[x * 2u + 1u]) << 8u, blue = v & 31u, green = v >> 5u & 63u, red = v >> 11u;
			to[x] = (blue << 3u | blue >> 2u) | (green << 2u | green >> 4u) << 8u | (red << 3u | red >> 2u) << 16u | 0xFF000000u;
		}
		break;
	case OldPixels::Bits555:
		for (uint32_t x = 0u; x < count; ++x)
		{
			const uint32_t v = b[x * 2u] | static_cast<uint32_t>(b[x * 2u + 1u]) << 8u, blue = v & 31u, green = v >> 5u & 31u, red = v >> 10u & 31u;
			to[x] = (blue << 3u | blue >> 2u) | (green << 3u | green >> 2u) << 8u | (red << 3u | red >> 2u) << 16u | 0xFF000000u;
		}
		break;
	default:
		break;
	}
}

} // namespace xemfg_standalone
