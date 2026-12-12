#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Shared cross-session crash-latch policy keyed by (build, device_id, driver_version).
// Pure cross-platform header (zero Win32 dependencies) reused by both the CUDA route and
// DP4A Performance so latch formatting, parsing, key matching, and force-override env checks
// share one canonical implementation.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace xefg_crash_latch
{
	inline constexpr uint64_t kStableLaunchesThreshold = 120u;

	struct CrashLatchKey
	{
		std::string build;
		uint32_t deviceId = 0u;
		std::string driverVersion;

		bool Valid() const noexcept
		{
			return !build.empty() && deviceId != 0u;
		}

		bool operator==(const CrashLatchKey& other) const noexcept
		{
			return build == other.build &&
				deviceId == other.deviceId &&
				driverVersion == other.driverVersion;
		}
	};

	struct CrashLatchRecord
	{
		bool armed = false;
		CrashLatchKey key;
	};

	enum class CrashLatchDecision : uint8_t
	{
		Proceed = 0,       // No matching armed latch: proceed normally
		LatchedOff = 1,    // Previous session armed latch for same (build, device, driver) and never cleared it
		ForceOverride = 2, // Matching armed latch bypassed via explicit *_FORCE=1 environment variable
	};

	inline std::string TrimAscii(std::string_view sv)
	{
		size_t b = 0;
		size_t e = sv.size();
		while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n'))
			++b;
		while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n'))
			--e;
		return std::string(sv.substr(b, e - b));
	}

	inline bool IsForceOverrideEnvValue(std::wstring_view raw) noexcept
	{
		size_t b = 0;
		size_t e = raw.size();
		while (b < e && (raw[b] == L' ' || raw[b] == L'\t' || raw[b] == L'\r' || raw[b] == L'\n'))
			++b;
		while (e > b && (raw[e - 1] == L' ' || raw[e - 1] == L'\t' || raw[e - 1] == L'\r' || raw[e - 1] == L'\n'))
			--e;
		const std::wstring_view sv = raw.substr(b, e - b);
		return sv == L"1" || sv == L"true" || sv == L"TRUE" || sv == L"True" ||
			sv == L"on" || sv == L"ON" || sv == L"On" || sv == L"yes" || sv == L"YES";
	}

	inline std::string FormatDriverVersion(uint64_t umdQuadPart)
	{
		if (umdQuadPart == 0u)
			return "unknown";
		const uint32_t a = static_cast<uint32_t>((umdQuadPart >> 48) & 0xFFFFu);
		const uint32_t b = static_cast<uint32_t>((umdQuadPart >> 32) & 0xFFFFu);
		const uint32_t c = static_cast<uint32_t>((umdQuadPart >> 16) & 0xFFFFu);
		const uint32_t d = static_cast<uint32_t>(umdQuadPart & 0xFFFFu);
		char buf[48]{};
		std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", a, b, c, d);
		return std::string(buf);
	}

	inline std::string FormatCrashLatchRecord(const CrashLatchRecord& rec)
	{
		char devBuf[16]{};
		std::snprintf(devBuf, sizeof(devBuf), "0x%04x", rec.key.deviceId);
		std::string out;
		out += "state=";
		out += rec.armed ? "armed" : "clear";
		out += "\nbuild=";
		out += rec.key.build;
		out += "\ndevice=";
		out += devBuf;
		out += "\ndriver=";
		out += rec.key.driverVersion.empty() ? "unknown" : rec.key.driverVersion;
		out += "\n";
		return out;
	}

	inline CrashLatchRecord ParseCrashLatchRecord(std::string_view text)
	{
		CrashLatchRecord rec{};
		size_t pos = 0;
		while (pos < text.size())
		{
			size_t nl = text.find('\n', pos);
			if (nl == std::string_view::npos)
				nl = text.size();
			const std::string line = TrimAscii(text.substr(pos, nl - pos));
			pos = (nl < text.size()) ? (nl + 1) : text.size();
			const size_t eq = line.find('=');
			if (eq == std::string::npos)
				continue;
			const std::string_view k(line.data(), eq);
			const std::string v = TrimAscii(std::string_view(line).substr(eq + 1));
			if (k == "state")
			{
				rec.armed = (v == "armed");
			}
			else if (k == "build")
			{
				rec.key.build = v;
			}
			else if (k == "device")
			{
				const bool hex = v.size() > 2 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X');
				const char* digits = v.c_str() + (hex ? 2 : 0);
				char* end = nullptr;
				const unsigned long parsed = std::strtoul(digits, &end, hex ? 16 : 10);
				if (end && end != digits && parsed <= 0xFFFFFFFFul)
					rec.key.deviceId = static_cast<uint32_t>(parsed);
			}
			else if (k == "driver")
			{
				rec.key.driverVersion = v;
			}
		}
		return rec;
	}

	inline CrashLatchDecision EvaluateCrashLatch(const CrashLatchRecord& stored,
		const CrashLatchKey& current, bool forceOverride) noexcept
	{
		if (!stored.armed || !stored.key.Valid() || !current.Valid())
			return CrashLatchDecision::Proceed;
		if (!(stored.key == current))
			return CrashLatchDecision::Proceed;
		return forceOverride ? CrashLatchDecision::ForceOverride : CrashLatchDecision::LatchedOff;
	}
} // namespace xefg_crash_latch
