#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for host-mode resource tag validity classification (O0b).
// Zero graphics-API or SDK dependencies so Linux CI exercises it directly.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace host_reads_done
{

inline constexpr uint64_t kDefaultWindowMs = 10'000ull;

enum class ResType : uint8_t
{
	Depth = 0,
	MotionVector = 1,
	Ui = 2,
	Hudless = 3,
	Backbuffer = 4,
	Other = 5,
	Count = 6
};

enum class Validity : uint8_t
{
	OnlyNow = 0,
	UntilPresent = 1,
	Unknown = 2
};

struct TagCounts
{
	uint32_t n[static_cast<size_t>(ResType::Count)][3]{};

	void Reset() noexcept
	{
		for (size_t i = 0; i < static_cast<size_t>(ResType::Count); ++i)
		{
			n[i][0] = 0u;
			n[i][1] = 0u;
			n[i][2] = 0u;
		}
	}

	void Add(ResType type, Validity validity) noexcept
	{
		const size_t ti = static_cast<size_t>(type);
		const size_t vi = static_cast<size_t>(validity);
		if (ti < static_cast<size_t>(ResType::Count) && vi < 3u)
			++n[ti][vi];
	}

	uint64_t TotalTags() const noexcept
	{
		uint64_t total = 0u;
		for (size_t i = 0; i < static_cast<size_t>(ResType::Count); ++i)
			total += static_cast<uint64_t>(n[i][0]) + static_cast<uint64_t>(n[i][1]) + static_cast<uint64_t>(n[i][2]);
		return total;
	}
};

inline const char* ValiditySummary(const TagCounts& c, ResType t) noexcept
{
	const size_t ti = static_cast<size_t>(t);
	if (ti >= static_cast<size_t>(ResType::Count))
		return "none";
	const uint32_t onlyNow = c.n[ti][static_cast<size_t>(Validity::OnlyNow)];
	const uint32_t untilPresent = c.n[ti][static_cast<size_t>(Validity::UntilPresent)];
	const uint32_t unknown = c.n[ti][static_cast<size_t>(Validity::Unknown)];
	if (onlyNow == 0u && untilPresent == 0u && unknown == 0u)
		return "none";
	if (unknown > 0u)
		return "unknown";
	if (onlyNow > 0u && untilPresent > 0u)
		return "mixed";
	if (onlyNow > 0u)
		return "only_now";
	return "until_present";
}

struct Decision
{
	bool eligible = false;
	const char* reason = "fg_off";
};

// Fixed priority order:
// fg_off, no_tags, unknown_validity,
// until_present_depth, until_present_mv, until_present_hudless, until_present_ui,
// until_present_other, ok.
// Backbuffer being tagged UntilPresent does not affect eligible (swapchain always reads it at Present).
inline Decision Decide(const TagCounts& c, bool fgEnabled) noexcept
{
	if (!fgEnabled)
		return { false, "fg_off" };
	if (c.TotalTags() == 0u)
		return { false, "no_tags" };
	for (size_t i = 0; i < static_cast<size_t>(ResType::Count); ++i)
	{
		if (c.n[i][static_cast<size_t>(Validity::Unknown)] > 0u)
			return { false, "unknown_validity" };
	}
	if (c.n[static_cast<size_t>(ResType::Depth)][static_cast<size_t>(Validity::UntilPresent)] > 0u)
		return { false, "until_present_depth" };
	if (c.n[static_cast<size_t>(ResType::MotionVector)][static_cast<size_t>(Validity::UntilPresent)] > 0u)
		return { false, "until_present_mv" };
	if (c.n[static_cast<size_t>(ResType::Hudless)][static_cast<size_t>(Validity::UntilPresent)] > 0u)
		return { false, "until_present_hudless" };
	if (c.n[static_cast<size_t>(ResType::Ui)][static_cast<size_t>(Validity::UntilPresent)] > 0u)
		return { false, "until_present_ui" };
	if (c.n[static_cast<size_t>(ResType::Other)][static_cast<size_t>(Validity::UntilPresent)] > 0u)
		return { false, "until_present_other" };
	return { true, "ok" };
}

inline std::string FormatTagValidityJson(const TagCounts& c)
{
	char buf[256]{};
	const int n = std::snprintf(buf, sizeof(buf),
		"{\"depth\":\"%s\",\"mv\":\"%s\",\"hudless\":\"%s\",\"ui\":\"%s\",\"backbuffer\":\"%s\"}",
		ValiditySummary(c, ResType::Depth),
		ValiditySummary(c, ResType::MotionVector),
		ValiditySummary(c, ResType::Hudless),
		ValiditySummary(c, ResType::Ui),
		ValiditySummary(c, ResType::Backbuffer));
	return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

inline std::string FormatDecisionJson(const Decision& d, uint64_t totalTags)
{
	const char* reason = (d.reason && d.reason[0] != '\0') ? d.reason : "unknown";
	char buf[256]{};
	const int n = std::snprintf(buf, sizeof(buf),
		"host_reads_done {\"eligible\":%s,\"reason\":\"%s\",\"tags\":%llu}",
		d.eligible ? "true" : "false",
		reason,
		static_cast<unsigned long long>(totalTags));
	return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

} // namespace host_reads_done
