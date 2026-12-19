#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace bridge_fault_test
{
	enum class Kind : uint8_t
	{
		None = 0,
		Intel = 1,
		Wmma = 2
	};

	inline constexpr uint32_t kMaxStallMs = 5000u;
	inline constexpr uint64_t kDefaultStallAt = 600u;

	struct Config
	{
		uint32_t stallMs = 0u;
		Kind stallKind = Kind::None;
		uint64_t stallAt = kDefaultStallAt;
		uint64_t closeFailAt = 0u;
	};

	namespace detail
	{
		inline std::string_view TrimAscii(std::string_view raw) noexcept
		{
			while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n'))
				raw.remove_prefix(1u);
			while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n'))
				raw.remove_suffix(1u);
			return raw;
		}

		inline bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept
		{
			if (a.size() != b.size())
				return false;
			for (size_t i = 0; i < a.size(); ++i)
			{
				const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] - 'A' + 'a') : a[i];
				const char cb = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<char>(b[i] - 'A' + 'a') : b[i];
				if (ca != cb)
					return false;
			}
			return true;
		}
	} // namespace detail

	inline uint32_t ParseStallMs(std::string_view raw) noexcept
	{
		raw = detail::TrimAscii(raw);
		if (raw.empty())
			return 0u;
		uint64_t val = 0u;
		for (const char ch : raw)
		{
			if (ch < '0' || ch > '9')
				return 0u;
			const uint64_t d = static_cast<uint64_t>(ch - '0');
			if (val > (static_cast<uint64_t>(kMaxStallMs) - d) / 10u)
				return kMaxStallMs;
			val = val * 10u + d;
		}
		return (val > kMaxStallMs) ? kMaxStallMs : static_cast<uint32_t>(val);
	}

	inline Kind ParseStallKind(std::string_view raw) noexcept
	{
		raw = detail::TrimAscii(raw);
		if (detail::EqualsIgnoreCaseAscii(raw, "intel"))
			return Kind::Intel;
		if (detail::EqualsIgnoreCaseAscii(raw, "wmma"))
			return Kind::Wmma;
		return Kind::None;
	}

	inline uint64_t ParsePositiveIndex(std::string_view raw, uint64_t fallback) noexcept
	{
		raw = detail::TrimAscii(raw);
		if (raw.empty())
			return fallback;
		uint64_t val = 0u;
		for (const char ch : raw)
		{
			if (ch < '0' || ch > '9')
				return fallback;
			const uint64_t d = static_cast<uint64_t>(ch - '0');
			if (val > (UINT64_MAX - d) / 10u)
				return UINT64_MAX;
			val = val * 10u + d;
		}
		return (val == 0u) ? fallback : val;
	}

	inline Config ParseConfig(
		std::string_view msRaw,
		std::string_view kindRaw,
		std::string_view atRaw,
		std::string_view closeFailRaw) noexcept
	{
		Config c{};
		c.stallMs = ParseStallMs(msRaw);
		c.stallKind = ParseStallKind(kindRaw);
		c.stallAt = ParsePositiveIndex(atRaw, kDefaultStallAt);
		c.closeFailAt = ParsePositiveIndex(closeFailRaw, 0u);
		return c;
	}

	inline bool IsStallEnabled(const Config& c, Kind kind) noexcept
	{
		return c.stallMs > 0u && kind != Kind::None && c.stallKind == kind;
	}

	inline bool ShouldTriggerStall(const Config& c, Kind kind, uint64_t jobIndex, bool alreadyFired) noexcept
	{
		return !alreadyFired && IsStallEnabled(c, kind) && jobIndex == c.stallAt;
	}

	inline bool ShouldTriggerCloseFail(const Config& c, uint64_t closeIndex, bool alreadyFired) noexcept
	{
		return !alreadyFired && c.closeFailAt > 0u && closeIndex == c.closeFailAt;
	}

	inline const char* KindName(Kind kind) noexcept
	{
		switch (kind)
		{
		case Kind::Intel: return "intel";
		case Kind::Wmma: return "wmma";
		default: return "none";
		}
	}

	inline std::string FormatTestStallJson(Kind kind, uint32_t ms, uint64_t at)
	{
		char buf[128]{};
		std::snprintf(buf, sizeof(buf),
			"{\"kind\":\"%s\",\"ms\":%u,\"at\":%llu}",
			KindName(kind),
			static_cast<unsigned>(ms),
			static_cast<unsigned long long>(at));
		return std::string(buf);
	}
} // namespace bridge_fault_test
