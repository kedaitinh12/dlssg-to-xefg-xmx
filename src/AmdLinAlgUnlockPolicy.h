#pragma once

#include <cstdint>
#include <string>
#include <string_view>

// Pure C++20 policy for built-in AMD RDNA 3 D3D12 SM 6.10 Linear Algebra unlock (v17r90).
// No Win32/D3D12 dependencies so it can be unit-tested on Linux in policy_test.cpp.
namespace AmdLinAlgUnlockPolicy
{
	// D3D12 UMD DDI caps type for LinearAlgebraTier (UINT) and Tier 1.0 value (0x10).
	constexpr int kCapsLinearAlgebraTier = 1110;
	constexpr uint32_t kLinearAlgebraTier1_0 = 0x10u;

	// Auto-disable unlock after this many consecutive unclean sessions.
	constexpr uint32_t kMaxConsecutiveUncleanSessions = 2u;

	enum class EnvControl : uint8_t
	{
		Auto = 0,
		Disabled = 1,
		Force = 2,
	};

	struct SessionLatchState
	{
		uint32_t uncleanStreak = 0u;
		bool armed = false;
	};

	enum class UnlockDecision : uint8_t
	{
		Proceed = 0,
		ForceOverride = 1,
		DisabledByEnv = 2,
		YieldToStandaloneAsi = 3,
		MissingTargetDll = 4,
		LatchedOff = 5,
		NotRdna3 = 6,
		BadTargetDll = 7,
	};

	namespace detail
	{
		constexpr wchar_t ToLowerAscii(wchar_t c) noexcept
		{
			return (c >= L'A' && c <= L'Z') ? static_cast<wchar_t>(c - L'A' + L'a') : c;
		}

		constexpr char ToLowerAscii(char c) noexcept
		{
			return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
		}

		inline bool EqualsIgnoreCase(std::wstring_view a, std::wstring_view b) noexcept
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

		inline std::wstring_view TrimWide(std::wstring_view sv) noexcept
		{
			while (!sv.empty() && (sv.front() == L' ' || sv.front() == L'\t' || sv.front() == L'\r' || sv.front() == L'\n'))
				sv.remove_prefix(1);
			while (!sv.empty() && (sv.back() == L' ' || sv.back() == L'\t' || sv.back() == L'\r' || sv.back() == L'\n'))
				sv.remove_suffix(1);
			return sv;
		}
	} // namespace detail

	// Checked after the target file is found: the redirect only makes sense where RDNA 3 lacks LinAlg (RDNA 2 has no
	// WMMA, RDNA 4 drivers expose it), and only for an x64 file signed by AMD (it is loaded as the GPU driver)
	struct TargetChecks
	{
		bool hasRdna3 = false;
		bool hasRdna4 = false;
		bool x64 = false;
		bool amdSigned = false;
	};

	inline bool IsAmdSigner(std::string_view signer) noexcept
	{
		constexpr std::string_view kAmd = "advanced micro devices";
		if (signer.size() < kAmd.size())
			return false;
		for (size_t i = 0; i + kAmd.size() <= signer.size(); ++i)
		{
			bool match = true;
			for (size_t j = 0; j < kAmd.size() && match; ++j)
				match = detail::ToLowerAscii(signer[i + j]) == kAmd[j];
			if (match)
				return true;
		}
		return false;
	}

	inline UnlockDecision CheckTarget(const TargetChecks& t) noexcept
	{
		if (!t.hasRdna3 || t.hasRdna4)
			return UnlockDecision::NotRdna3;
		if (!t.x64 || !t.amdSigned)
			return UnlockDecision::BadTargetDll;
		return UnlockDecision::Proceed;
	}


	// Returns true only for the installed AMD DriverStore UMD (amdxc64.dll under \driverstore\filerepository\),
	// never for System32 or our local replacement amdxc64.dll.
	inline bool IsInstalledAmdUmdPath(std::wstring_view path) noexcept
	{
		if (path.empty())
			return false;

		size_t slashPos = path.find_last_of(L"\\/");
		const std::wstring_view leaf = (slashPos == std::wstring_view::npos) ? path : path.substr(slashPos + 1);
		if (!detail::EqualsIgnoreCase(leaf, L"amdxc64.dll"))
			return false;

		constexpr std::wstring_view kNeedle = L"\\driverstore\\filerepository\\";
		if (path.size() < kNeedle.size())
			return false;

		for (size_t i = 0; i + kNeedle.size() <= path.size(); ++i)
		{
			bool match = true;
			for (size_t j = 0; j < kNeedle.size(); ++j)
			{
				wchar_t ch = detail::ToLowerAscii(path[i + j]);
				if (ch == L'/')
					ch = L'\\';
				if (ch != kNeedle[j])
				{
					match = false;
					break;
				}
			}
			if (match)
				return true;
		}
		return false;
	}

	// Returns true when GetCaps returned LinearAlgebraTier == 0 for caps type 1110 and should be promoted to 1.0 (0x10).
	constexpr bool ShouldOverrideLinAlgTierCap(int capType, uint32_t dataSize, uint32_t currentTier) noexcept
	{
		return capType == kCapsLinearAlgebraTier &&
			dataSize == sizeof(uint32_t) &&
			currentTier == 0u;
	}

	// Parses XEFG_AMD_LINALG_UNLOCK environment variable.
	inline EnvControl ParseEnvControl(std::wstring_view raw) noexcept
	{
		const std::wstring_view s = detail::TrimWide(raw);
		if (s.empty())
			return EnvControl::Auto;
		if (detail::EqualsIgnoreCase(s, L"0") ||
			detail::EqualsIgnoreCase(s, L"off") ||
			detail::EqualsIgnoreCase(s, L"false") ||
			detail::EqualsIgnoreCase(s, L"no") ||
			detail::EqualsIgnoreCase(s, L"disable") ||
			detail::EqualsIgnoreCase(s, L"disabled"))
		{
			return EnvControl::Disabled;
		}
		if (detail::EqualsIgnoreCase(s, L"force") ||
			detail::EqualsIgnoreCase(s, L"override") ||
			detail::EqualsIgnoreCase(s, L"2"))
		{
			return EnvControl::Force;
		}
		return EnvControl::Auto;
	}

	inline std::string FormatSessionState(const SessionLatchState& state)
	{
		std::string out;
		out.reserve(40);
		out += "unclean_streak=";
		out += std::to_string(state.uncleanStreak);
		out += "\narmed=";
		out += state.armed ? "1\n" : "0\n";
		return out;
	}

	inline SessionLatchState ParseSessionState(std::string_view text) noexcept
	{
		SessionLatchState state{};
		size_t pos = 0;
		while (pos < text.size())
		{
			size_t end = text.find('\n', pos);
			if (end == std::string_view::npos)
				end = text.size();
			std::string_view line = text.substr(pos, end - pos);
			if (!line.empty() && line.back() == '\r')
				line.remove_suffix(1);
			pos = (end < text.size()) ? (end + 1) : text.size();

			const size_t eq = line.find('=');
			if (eq == std::string_view::npos)
				continue;
			const std::string_view key = line.substr(0, eq);
			const std::string_view val = line.substr(eq + 1);
			if (key == "unclean_streak")
			{
				uint32_t parsed = 0u;
				bool any = false;
				for (char c : val)
				{
					if (c >= '0' && c <= '9')
					{
						any = true;
						if (parsed < 1000u)
							parsed = parsed * 10u + static_cast<uint32_t>(c - '0');
					}
					else
					{
						break;
					}
				}
				if (any)
					state.uncleanStreak = parsed;
			}
			else if (key == "armed")
			{
				state.armed = (!val.empty() && (val[0] == '1' || detail::ToLowerAscii(val[0]) == 't'));
			}
		}
		return state;
	}

	// Evaluates whether built-in AmdLinAlgUnlock should activate for this session and computes the persisted next state.
	// If the previous session had unlock armed and ended uncleanly, uncleanStreak increments; if it ended cleanly,
	// uncleanStreak resets to 0. Once uncleanStreak reaches kMaxConsecutiveUncleanSessions (2), unlock latches off
	// unless EnvControl::Force is explicitly set.
	inline UnlockDecision EvaluateUnlockPolicy(
		bool hasStandaloneAsi,
		bool hasTargetDll,
		EnvControl env,
		const SessionLatchState& stored,
		bool prevSessionUnclean,
		SessionLatchState& outNextState) noexcept
	{
		uint32_t nextStreak = stored.uncleanStreak;
		if (stored.armed)
		{
			nextStreak = prevSessionUnclean ? (stored.uncleanStreak + 1u) : 0u;
		}

		if (env == EnvControl::Disabled)
		{
			outNextState = { nextStreak, false };
			return UnlockDecision::DisabledByEnv;
		}
		if (hasStandaloneAsi)
		{
			outNextState = { nextStreak, false };
			return UnlockDecision::YieldToStandaloneAsi;
		}
		if (!hasTargetDll)
		{
			outNextState = { nextStreak, false };
			return UnlockDecision::MissingTargetDll;
		}
		if (nextStreak >= kMaxConsecutiveUncleanSessions)
		{
			if (env == EnvControl::Force)
			{
				outNextState = { nextStreak, true };
				return UnlockDecision::ForceOverride;
			}
			outNextState = { nextStreak, false };
			return UnlockDecision::LatchedOff;
		}

		outNextState = { nextStreak, true };
		return UnlockDecision::Proceed;
	}
} // namespace AmdLinAlgUnlockPolicy
