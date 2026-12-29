#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Shared cross-session crash-latch policy keyed by (build, device_id, driver_version).
// Pure cross-platform header (zero Win32 dependencies) reused by both the CUDA route and
// DP4A Performance so latch formatting, parsing, key matching, and force-override env checks
// share one canonical implementation.

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace xefg_crash_latch
{
	inline constexpr uint64_t kStableLaunchesThreshold = 120u;

	inline constexpr uint32_t kAutoRetryAfterLatchedSessions = 2u;
	inline constexpr uint32_t kMaxAutoRetries = 1u;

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
		uint32_t latchedSessions = 0;
		uint32_t retries = 0;
	};

	enum class CrashLatchDecision : uint8_t
	{
		Proceed = 0,       // No matching armed latch: proceed normally
		LatchedOff = 1,    // Previous session armed latch for same (build, device, driver) and never cleared it
		ForceOverride = 2, // Matching armed latch bypassed via explicit *_FORCE=1 environment variable
		AutoRetry = 3,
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
		out += "\nlatched_sessions=" + std::to_string(rec.latchedSessions);
		out += "\nretries=" + std::to_string(rec.retries) + "\n";
		return out;
	}

	inline CrashLatchRecord ParseCrashLatchRecord(std::string_view text)
	{
		CrashLatchRecord rec{};
		bool invalidCounter = false;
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
				if (end && end != digits && *end == '\0' && parsed <= 0xFFFFFFFFul)
					rec.key.deviceId = static_cast<uint32_t>(parsed);
			}
			else if (k == "driver")
			{
				rec.key.driverVersion = v;
			}
			else if (k == "latched_sessions" || k == "retries")
			{
				uint32_t value = 0;
				const auto end = v.data() + v.size();
				const auto parsed = std::from_chars(v.data(), end, value);
				if (parsed.ec != std::errc{} || parsed.ptr != end)
					invalidCounter = true;
				else if (k == "latched_sessions")
					rec.latchedSessions = value;
				else
					rec.retries = value;
			}
		}
		// Missing counters are legacy. Malformed counters must not grant a retry.
		if (invalidCounter)
			rec.retries = kMaxAutoRetries;
		return rec;
	}

	inline CrashLatchDecision EvaluateCrashLatch(const CrashLatchRecord& stored,
		const CrashLatchKey& current, bool forceOverride) noexcept
	{
		if (!stored.armed || !stored.key.Valid() || !current.Valid())
			return CrashLatchDecision::Proceed;
		if (!(stored.key == current))
			return CrashLatchDecision::Proceed;
		if (forceOverride)
			return CrashLatchDecision::ForceOverride;
		if (stored.retries >= kMaxAutoRetries)
			return CrashLatchDecision::LatchedOff;
		return stored.latchedSessions >= kAutoRetryAfterLatchedSessions
			? CrashLatchDecision::AutoRetry : CrashLatchDecision::LatchedOff;
	}

	// One instance per route per process. Caller serializes access. Keep the
	// launch decision fixed even when the second fallback writes sessions=2.
	struct CrashLatchSession
	{
		CrashLatchRecord record{};
		CrashLatchDecision decision = CrashLatchDecision::Proceed;
		bool counted = false;

		CrashLatchDecision Begin(const CrashLatchRecord& stored, const CrashLatchKey& key, bool force)
		{
			decision = EvaluateCrashLatch(stored, key, force);
			record = decision == CrashLatchDecision::Proceed ? CrashLatchRecord{ false, key } : stored;
			counted = false;
			return decision;
		}

		bool Hard() const noexcept
		{
			return decision == CrashLatchDecision::LatchedOff && record.retries >= kMaxAutoRetries;
		}

		template<class Write>
		void CountFallback(Write write)
		{
			if (decision != CrashLatchDecision::LatchedOff || Hard() || counted)
				return;
			counted = true;
			++record.latchedSessions;
			write(record);
		}

		const CrashLatchRecord& Arm() noexcept
		{
			record.armed = true;
			record.latchedSessions = 0;
			record.retries = decision == CrashLatchDecision::AutoRetry ? 1u : 0u;
			return record;
		}

		void Reset() noexcept
		{
			record.armed = false;
			record.latchedSessions = record.retries = 0;
			counted = false;
			decision = CrashLatchDecision::Proceed;
		}

		std::string Fields() const
		{
			return ",\"latched_sessions\":" + std::to_string(record.latchedSessions) +
				",\"retries\":" + std::to_string(record.retries) + ",\"hard\":" + (Hard() ? "true" : "false");
		}
	};
	// Which kernel crashed the driver, so that only that one is left out in the next sessions and not the whole path. Its record is
	// a file of its own, beside the path's. The file names a kernel for as long as the driver works on it: a session that ends in there
	// leaves the name behind.
	struct KernelLatch
	{
		std::string name;
		bool open = false;            // the driver was working on it when the file was written
		uint32_t latchedSessions = 0; // since the crash, those that wanted it and did without
		uint32_t retries = 0;
	};

	struct KernelLatchRecord
	{
		CrashLatchKey key;
		std::vector<KernelLatch> kernels;
	};

	// Letters, digits, '_', '-' and '.', as shader files are called. Others would not come back from the file as they went in
	inline bool ValidKernelName(std::string_view name) noexcept
	{
		for (const char c : name)
			if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.'))
				return false;
		return !name.empty() && name.size() <= 128u;
	}

	inline std::string FormatKernelLatchRecord(const KernelLatchRecord& rec)
	{
		// The key's lines are the path's own, up to its counters
		std::string out = FormatCrashLatchRecord({ !rec.kernels.empty(), rec.key });
		out.resize(out.find("latched_sessions="));
		for (const auto& k : rec.kernels)
			out += "kernel=" + k.name + (k.open ? " open " : " off ") + std::to_string(k.latchedSessions) + " " + std::to_string(k.retries) + "\n";
		return out;
	}

	inline KernelLatchRecord ParseKernelLatchRecord(std::string_view text)
	{
		KernelLatchRecord rec{ ParseCrashLatchRecord(text).key, {} };
		while (!text.empty())
		{
			const size_t nl = text.find('\n');
			const std::string line = TrimAscii(text.substr(0, nl));
			text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1);
			if (line.compare(0, 7, "kernel=") != 0)
				continue;
			std::string word[4];
			size_t n = 0;
			for (const char c : line.substr(7))
			{
				if (c != ' ')
					word[n] += c;
				else if (++n == 4)
					break;
			}
			if (!ValidKernelName(word[0]))
				continue;
			// A line that was cut off or changed by hand still names a kernel that crashed. It must not grant a retry
			KernelLatch k{ word[0], word[1] == "open" };
			const auto number = [](const std::string& w, uint32_t& value) {
				const auto parsed = std::from_chars(w.data(), w.data() + w.size(), value);
				return !w.empty() && parsed.ec == std::errc{} && parsed.ptr == w.data() + w.size();
			};
			if (n != 3 || (word[1] != "open" && word[1] != "off") || !number(word[2], k.latchedSessions) || !number(word[3], k.retries))
				k.retries = kMaxAutoRetries;
			rec.kernels.push_back(std::move(k));
		}
		return rec;
	}

	// One instance per route per process, and the caller serializes access:
	//
	//   if (!latch.Allowed(name)) use the ordinary kernel;
	//   latch.Enter(name); write the file; CreateComputePipelineState, or the first dispatches; latch.Leave(name); write the file
	//
	// The file is written when Changed() says so, and deleted when Text() is empty. More than one kernel can be open at a time, from
	// several threads. A crash then leaves out all of them, and later sessions try them again one at a time, which tells them apart.
	struct KernelLatchSession
	{
		struct Kernel : KernelLatch
		{
			uint32_t inside = 0;  // how many are at it now
			bool off = false;     // crashed in an earlier session
			bool trying = false;  // and gets its retry in this one
			bool counted = false;
		};
		CrashLatchKey key;
		std::vector<Kernel> kernels;
		bool force = false;
		bool changed = false;

		// How many kernels the last session was in when it ended. The crash is theirs, so the path's own latch may let go of it
		uint32_t Begin(const KernelLatchRecord& stored, const CrashLatchKey& current, bool forceOverride)
		{
			key = current;
			force = forceOverride;
			kernels.clear();
			changed = false;
			if (!stored.key.Valid() || !(stored.key == current))
				return 0;
			uint32_t crashed = 0;
			bool retry = false;
			for (const auto& k : stored.kernels)
			{
				if (Find(k.name))
					continue;
				Kernel now{ k };
				now.off = true;
				if (k.open)
				{
					++crashed;
					now.open = false;
					now.latchedSessions = 0;
					changed = true;
				}
				else if (!retry && k.retries < kMaxAutoRetries && k.latchedSessions >= kAutoRetryAfterLatchedSessions)
					retry = now.trying = true;
				kernels.push_back(std::move(now));
			}
			return crashed;
		}

		// Also counts the session, so it's asked where the kernel would be used and not by a menu
		bool Allowed(std::string_view name)
		{
			Kernel* const k = Find(name);
			if (!k || !k->off || k->trying || force)
				return true;
			if (!k->counted && k->retries < kMaxAutoRetries)
			{
				k->counted = true;
				++k->latchedSessions;
				changed = true;
			}
			return false;
		}

		void Enter(std::string_view name)
		{
			if (!key.Valid() || !ValidKernelName(name))
				return;
			Kernel* k = Find(name);
			if (!k)
			{
				kernels.push_back({});
				k = &kernels.back();
				k->name = name;
			}
			if (k->inside++)
				return;
			k->open = changed = true;
			if (k->trying)
				k->retries = kMaxAutoRetries; // a crash in here is its last one
		}

		// It got through, which also clears a crash of an earlier session
		void Leave(std::string_view name)
		{
			for (size_t i = 0; i < kernels.size(); ++i)
			{
				if (kernels[i].name != name || !kernels[i].inside || --kernels[i].inside)
					continue;
				kernels.erase(kernels.begin() + static_cast<std::ptrdiff_t>(i));
				changed = true;
				return;
			}
		}

		// The game closes in the middle of it, which is no crash
		void CleanExit()
		{
			for (size_t i = kernels.size(); i--;)
			{
				Kernel& k = kernels[i];
				if (!k.open)
					continue;
				changed = true;
				k.open = false;
				k.inside = 0;
				if (k.trying)
					k.retries = 0;
				if (!k.off)
					kernels.erase(kernels.begin() + static_cast<std::ptrdiff_t>(i));
			}
		}

		// The menu's Retry
		void Reset()
		{
			for (size_t i = kernels.size(); i--;)
			{
				if (kernels[i].inside)
					kernels[i].off = kernels[i].trying = false;
				else
					kernels.erase(kernels.begin() + static_cast<std::ptrdiff_t>(i));
			}
			changed = true;
		}

		bool Changed() noexcept
		{
			const bool was = changed;
			changed = false;
			return was;
		}

		std::string Text() const
		{
			return kernels.empty() ? std::string{} : FormatKernelLatchRecord({ key, { kernels.begin(), kernels.end() } });
		}

		// The names of those that are left out, for the menu and the log
		std::string LeftOut() const
		{
			std::string out;
			for (const auto& k : kernels)
				if (k.off && !k.trying && !force)
					out += (out.empty() ? "" : ", ") + k.name;
			return out;
		}

	private:
		Kernel* Find(std::string_view name) noexcept
		{
			for (auto& k : kernels)
				if (k.name == name)
					return &k;
			return nullptr;
		}
	};
} // namespace xefg_crash_latch
