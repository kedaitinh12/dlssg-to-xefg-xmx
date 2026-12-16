// Pure parsing policy for XEFG_* environment variable overrides (v17r96).
// Kept free of Windows headers so unit tests compile and run on Linux.
#pragma once

#include "Plugin.h"
#include "MfgPort/NetworkPortPolicy.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace EnvOverridePolicy
{
	inline char ToLowerAscii(char c) noexcept
	{
		return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
	}

	inline std::string_view TrimAscii(std::string_view s) noexcept
	{
		while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
			s.remove_prefix(1);
		while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
			s.remove_suffix(1);
		return s;
	}

	inline bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept
	{
		if (a.size() != b.size())
			return false;
		for (size_t i = 0; i < a.size(); ++i)
		{
			if (ToLowerAscii(a[i]) != ToLowerAscii(b[i]))
				return false;
		}
		return true;
	}

	// Parses XEFG_NETWORK_PATH:
	//   - empty / whitespace-only -> nullopt (invalid = false)
	//   - "auto"                  -> nullopt (invalid = false; leave auto-selection alone)
	//   - "xmx_port" | "0"        -> Plugin::Path::XmxPort
	//   - "cuda"     | "1"        -> Plugin::Path::Cuda
	//   - "fallback" | "2"        -> Plugin::Path::Fallback
	//   - "xmx_native" | "3"      -> Plugin::Path::XmxNative
	//   - "wmma"     | "4"        -> Plugin::Path::Wmma
	//   - "dp4a_perf" | "5"       -> Plugin::Path::Dp4aPerformance
	//   - anything else           -> nullopt (invalid = true)
	inline std::optional<Plugin::Path> ParseNetworkPathEnv(std::string_view raw, bool* invalid = nullptr) noexcept
	{
		if (invalid)
			*invalid = false;
		const std::string_view v = TrimAscii(raw);
		if (v.empty() || EqualsIgnoreCaseAscii(v, "auto"))
			return std::nullopt;

		if (EqualsIgnoreCaseAscii(v, "xmx_port") || v == "0")
			return Plugin::Path::XmxPort;
		if (EqualsIgnoreCaseAscii(v, "cuda") || v == "1")
			return Plugin::Path::Cuda;
		if (EqualsIgnoreCaseAscii(v, "fallback") || v == "2")
			return Plugin::Path::Fallback;
		if (EqualsIgnoreCaseAscii(v, "xmx_native") || v == "3")
			return Plugin::Path::XmxNative;
		if (EqualsIgnoreCaseAscii(v, "wmma") || v == "4")
			return Plugin::Path::Wmma;
		if (EqualsIgnoreCaseAscii(v, "dp4a_perf") || v == "5")
			return Plugin::Path::Dp4aPerformance;

		if (invalid)
			*invalid = true;
		return std::nullopt;
	}

	inline const char* NetworkPathEnvName(Plugin::Path path) noexcept
	{
		switch (path)
		{
		case Plugin::Path::XmxPort: return "xmx_port";
		case Plugin::Path::Cuda: return "cuda";
		case Plugin::Path::Fallback: return "fallback";
		case Plugin::Path::XmxNative: return "xmx_native";
		case Plugin::Path::Wmma: return "wmma";
		case Plugin::Path::Dp4aPerformance: return "dp4a_perf";
		}
		return "unknown";
	}

	// Parses boolean env values:
	//   - empty / whitespace-only        -> nullopt (invalid = false)
	//   - "1" | "on"  | "true"  | "yes"  -> true
	//   - "0" | "off" | "false" | "no"   -> false
	//   - anything else                  -> nullopt (invalid = true)
	inline std::optional<bool> ParseBoolEnv(std::string_view raw, bool* invalid = nullptr) noexcept
	{
		if (invalid)
			*invalid = false;
		const std::string_view v = TrimAscii(raw);
		if (v.empty())
			return std::nullopt;

		if (v == "1" || EqualsIgnoreCaseAscii(v, "on") || EqualsIgnoreCaseAscii(v, "true") || EqualsIgnoreCaseAscii(v, "yes"))
			return true;
		if (v == "0" || EqualsIgnoreCaseAscii(v, "off") || EqualsIgnoreCaseAscii(v, "false") || EqualsIgnoreCaseAscii(v, "no"))
			return false;

		if (invalid)
			*invalid = true;
		return std::nullopt;
	}

	// Parses an upstream DLSSG_TO_XEFG_* boolean env value (v17r98):
	//   - empty / whitespace-only            -> nullopt (treated as unset)
	//   - first non-whitespace char == '0'   -> false
	//   - any other first char ("1", "yes")  -> true
	inline std::optional<bool> ParseUpstreamBoolEnv(std::string_view raw) noexcept
	{
		const std::string_view v = TrimAscii(raw);
		if (v.empty())
			return std::nullopt;
		return v.front() != '0';
	}

	struct AliasedBoolResolution
	{
		std::optional<bool> value;
		const char* source = nullptr; // primaryName or aliasName when resolved or invalid
		bool usedAlias = false;
		bool invalid = false;         // true when primary was non-empty and failed ParseBoolEnv
	};

	// Resolves a boolean override with an upstream alias (v17r98).
	// Precedence: primary (XEFG_*) > alias (DLSSG_TO_XEFG_*) > unset (INI/default).
	// If primary is present (non-empty after trim) but invalid, the alias is NOT applied
	// and invalid=true is reported so misconfigured XEFG_* values surface in env_overrides.
	inline AliasedBoolResolution ResolveAliasedBoolEnv(
		std::optional<std::string_view> primaryRaw,
		const char* primaryName,
		std::optional<std::string_view> aliasRaw,
		const char* aliasName) noexcept
	{
		AliasedBoolResolution res{};
		if (primaryRaw.has_value())
		{
			bool inv = false;
			if (const auto parsed = ParseBoolEnv(*primaryRaw, &inv); parsed.has_value())
			{
				res.value = *parsed;
				res.source = primaryName;
				res.usedAlias = false;
				return res;
			}
			if (inv)
			{
				res.invalid = true;
				res.source = primaryName;
				return res;
			}
			// primaryRaw was empty / whitespace-only -> treat as unset, fall through to alias.
		}

		if (aliasRaw.has_value())
		{
			if (const auto parsed = ParseUpstreamBoolEnv(*aliasRaw); parsed.has_value())
			{
				res.value = *parsed;
				res.source = aliasName;
				res.usedAlias = true;
				return res;
			}
		}

		return res;
	}

	// Parses XEFG_PACING_MODE:
	//   - "xefg" | "native" | "0"                      -> 1 (XeFG Native)
	//   - "auto" | "hostwait" | "host_present_wait"|"1"-> 0 (Auto / HostPresentWait)
	inline std::optional<int32_t> ParsePacingModeEnv(std::string_view raw, bool* invalid = nullptr) noexcept
	{
		if (invalid)
			*invalid = false;
		const std::string_view v = TrimAscii(raw);
		if (v.empty())
			return std::nullopt;

		if (EqualsIgnoreCaseAscii(v, "xefg") || EqualsIgnoreCaseAscii(v, "native") || v == "0")
			return 1;
		if (EqualsIgnoreCaseAscii(v, "auto") || EqualsIgnoreCaseAscii(v, "hostwait") ||
		    EqualsIgnoreCaseAscii(v, "host_present_wait") || v == "1")
			return 0;

		if (invalid)
			*invalid = true;
		return std::nullopt;
	}

	// Parses XEFG_FLIP_METERING:
	//   - "auto"               -> 0
	//   - "on"  | "true" | "1" -> 1
	//   - "off" | "false"| "0" -> 2
	inline std::optional<int32_t> ParseFlipMeteringEnv(std::string_view raw, bool* invalid = nullptr) noexcept
	{
		if (invalid)
			*invalid = false;
		const std::string_view v = TrimAscii(raw);
		if (v.empty())
			return std::nullopt;

		if (EqualsIgnoreCaseAscii(v, "auto"))
			return 0;
		if (EqualsIgnoreCaseAscii(v, "on") || EqualsIgnoreCaseAscii(v, "true") || v == "1")
			return 1;
		if (EqualsIgnoreCaseAscii(v, "off") || EqualsIgnoreCaseAscii(v, "false") || v == "0")
			return 2;

		if (invalid)
			*invalid = true;
		return std::nullopt;
	}

	// Parses XEFG_NETWORK_PORT_BACKEND (v17r101):
	//   - "auto" | "0"                -> 0
	//   - "dot"  | "dotproduct" | "1" -> 1
	//   - "linalg" | "2"              -> 2
	//   - "off"  | "none" | "3"       -> 3
	inline std::optional<int32_t> ParseNetworkPortBackendEnv(std::string_view raw, bool* invalid = nullptr) noexcept
	{
		if (const auto parsed = xefg_network_port::ParseNetworkPortBackendEnv(raw, invalid); parsed.has_value())
			return static_cast<int32_t>(*parsed);
		return std::nullopt;
	}

	// Sanitizes an arbitrary env value for safe embedding in a double-quoted log field.
	inline std::string SanitizeForLog(std::string_view raw)
	{
		const std::string_view v = TrimAscii(raw);
		std::string out;
		out.reserve(v.size());
		for (char c : v)
		{
			if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20 || static_cast<unsigned char>(c) >= 0x7F)
				out.push_back('_');
			else
				out.push_back(c);
		}
		return out;
	}
} // namespace EnvOverridePolicy
