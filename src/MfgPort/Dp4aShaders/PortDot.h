#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Minimal struct definitions extracted from upstream dlssg-to-xefg src/shaders/PortDot.h
// (upstream archive SHA-256: be841cbd7eb2709a72f73ae640b25e17b1ffed61b66c0bf0685ae9da85ee6bbe, 2026-12-13).
// Excludes the Vulkan SPIR-V tables from upstream PortDot.h; only the two descriptor structs
// referenced by PortDotDxil.h are kept here.

#include <cstddef>
#include <cstdint>

struct PortDotConv
{
	const uint8_t* blob;
	size_t size;
	uint32_t OC, PX, LANES, WAVES, KSPLIT;
};

struct PortUNetDotVariant
{
	const uint8_t* blob;
	size_t size;
	uint32_t OC, PX, LANES, WAVES, OSPLIT, BSPLIT, TW;
	bool patch, fused;
};

static_assert(sizeof(void*) == 8 && sizeof(size_t) == 8, "PortDot.h expects 64-bit x64 layout");
static_assert(sizeof(PortDotConv) == 40, "PortDotConv layout changed vs upstream PortDotDxil.h");
static_assert(sizeof(PortUNetDotVariant) == 48, "PortUNetDotVariant layout changed vs upstream PortDotDxil.h");
