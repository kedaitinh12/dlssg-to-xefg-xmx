#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hud_shaders
{
	struct PrecompiledShaderEntry
	{
		const char* entry;
		const char* target;
		uint32_t flags;
		uint64_t srcFnv64;
		const uint8_t* bytes;
		size_t size;
	};

	struct LookupResult
	{
		const uint8_t* bytes = nullptr;
		size_t size = 0;
		const char* missReason = nullptr; // nullptr on hit; "missing" or "src_mismatch" on miss
	};

	// FNV-1a 64-bit hash over normalized HLSL source (CRLF -> LF) + NUL + entry + NUL + target + NUL + flags (LE32).
	inline uint64_t ComputeShaderKeyHash(const char* src, size_t len,
		const char* entry, const char* target, uint32_t flags) noexcept
	{
		constexpr uint64_t kOffsetBasis = 14695981039346656037ull;
		constexpr uint64_t kPrime = 1099511628211ull;
		uint64_t h = kOffsetBasis;
		auto feedByte = [&](uint8_t b) noexcept {
			h ^= static_cast<uint64_t>(b);
			h *= kPrime;
		};
		if (src && len > 0)
		{
			for (size_t i = 0; i < len; ++i)
			{
				if (src[i] == '\r' && (i + 1) < len && src[i + 1] == '\n')
					continue;
				feedByte(static_cast<uint8_t>(src[i]));
			}
		}
		feedByte(0u);
		if (entry)
		{
			for (const unsigned char* p = reinterpret_cast<const unsigned char*>(entry); *p; ++p)
				feedByte(*p);
		}
		feedByte(0u);
		if (target)
		{
			for (const unsigned char* p = reinterpret_cast<const unsigned char*>(target); *p; ++p)
				feedByte(*p);
		}
		feedByte(0u);
		feedByte(static_cast<uint8_t>(flags & 0xFFu));
		feedByte(static_cast<uint8_t>((flags >> 8) & 0xFFu));
		feedByte(static_cast<uint8_t>((flags >> 16) & 0xFFu));
		feedByte(static_cast<uint8_t>((flags >> 24) & 0xFFu));
		return h;
	}

	inline LookupResult FindPrecompiledInTable(
		const PrecompiledShaderEntry* table, size_t count,
		const char* src, size_t len,
		const char* entry, const char* target, uint32_t flags) noexcept
	{
		if (!table || count == 0 || !entry || !target)
			return { nullptr, 0, "missing" };

		const uint64_t wantedHash = ComputeShaderKeyHash(src, len, entry, target, flags);
		bool sawMatchingKey = false;
		for (size_t i = 0; i < count; ++i)
		{
			const auto& e = table[i];
			if (!e.entry || !e.target)
				continue;
			if (std::strcmp(e.entry, entry) == 0 && std::strcmp(e.target, target) == 0 && e.flags == flags)
			{
				sawMatchingKey = true;
				if (e.srcFnv64 == wantedHash && e.bytes != nullptr && e.size > 0)
					return { e.bytes, e.size, nullptr };
			}
		}
		return { nullptr, 0, sawMatchingKey ? "src_mismatch" : "missing" };
	}
}

#if defined(__has_include)
#  if __has_include("HudShadersPrecompiled.h")
#    define XEFG_HAS_PRECOMPILED_HUD_SHADERS 1
#    include "HudShadersPrecompiled.h"
#  endif
#endif

#if !defined(XEFG_HAS_PRECOMPILED_HUD_SHADERS)
#  define XEFG_HAS_PRECOMPILED_HUD_SHADERS 0
#  if defined(XEFG_REQUIRE_PRECOMPILED_HUD)
#    error "XEFG_REQUIRE_PRECOMPILED_HUD is set but obj/generated/HudShadersPrecompiled.h was not found"
#  endif
#endif

namespace hud_shaders
{
	inline LookupResult FindPrecompiledHudShader(const char* src, size_t len,
		const char* entry, const char* target, uint32_t flags) noexcept
	{
#if XEFG_HAS_PRECOMPILED_HUD_SHADERS
		return FindPrecompiledInTable(kPrecompiledHudShaders, kPrecompiledHudShaderCount,
			src, len, entry, target, flags);
#else
		(void)src;
		(void)len;
		(void)entry;
		(void)target;
		(void)flags;
		return { nullptr, 0, "missing" };
#endif
	}
}
