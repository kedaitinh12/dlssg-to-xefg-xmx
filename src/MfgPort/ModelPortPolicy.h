#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform helpers for ModelPort shared-memory overlap detection,
// XEFG_MODEL_PORT_SKIP parsing, and diagnostic event formatting (v17r58r, diagnostics only: no copy-on-write).

#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace xefg_model_port
{

enum class EditGroup : uint8_t
{
	Id       = 0,
	ReconTex = 1,
	Tables12 = 2,
	SchedT4  = 3,
	SchedT5  = 4,
	SchedT6  = 5,
	SchedT7  = 6,
	StrideT6 = 7,
	TensorFmt = 8,
	Graph    = 9,
};

inline constexpr uint32_t EditGroupBit(EditGroup g) noexcept
{
	return 1u << static_cast<uint32_t>(g);
}

inline constexpr const char* EditGroupName(EditGroup g) noexcept
{
	switch (g)
	{
	case EditGroup::Id:        return "id";
	case EditGroup::ReconTex:  return "recon_tex";
	case EditGroup::Tables12:  return "tables12";
	case EditGroup::SchedT4:   return "sched_t4";
	case EditGroup::SchedT5:   return "sched_t5";
	case EditGroup::SchedT6:   return "sched_t6";
	case EditGroup::SchedT7:   return "sched_t7";
	case EditGroup::StrideT6:  return "stride_t6";
	case EditGroup::TensorFmt: return "tensor_fmt";
	case EditGroup::Graph:     return "graph";
	default: return "unknown";
	}
}

inline constexpr EditGroup SchedGroupForTable(unsigned t) noexcept
{
	switch (t)
	{
	case 4u: return EditGroup::SchedT4;
	case 5u: return EditGroup::SchedT5;
	case 6u: return EditGroup::SchedT6;
	case 7u: return EditGroup::SchedT7;
	default: return EditGroup::SchedT4;
	}
}

// Every group: ShaderPort still installs, ModelPort writes nothing (model 16 is then unusable; DP4a A/B only).
inline constexpr uint32_t AllEditGroupsMask = (1u << (static_cast<uint32_t>(EditGroup::Graph) + 1u)) - 1u;

inline uint32_t ParseModelPortSkip(std::string_view spec, std::vector<std::string>* unknownOut = nullptr)
{
	uint32_t mask = 0u;
	size_t pos = 0u;
	while (pos <= spec.size())
	{
		const size_t comma = spec.find(',', pos);
		std::string_view tok = (comma == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
		while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.remove_prefix(1u);
		while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.remove_suffix(1u);
		if (!tok.empty())
		{
			std::string low;
			low.reserve(tok.size());
			for (char c : tok)
				low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

			if (low == "id")              mask |= EditGroupBit(EditGroup::Id);
			else if (low == "recon_tex")  mask |= EditGroupBit(EditGroup::ReconTex);
			else if (low == "tables12")   mask |= EditGroupBit(EditGroup::Tables12);
			else if (low == "sched_t4")   mask |= EditGroupBit(EditGroup::SchedT4);
			else if (low == "sched_t5")   mask |= EditGroupBit(EditGroup::SchedT5);
			else if (low == "sched_t6")   mask |= EditGroupBit(EditGroup::SchedT6);
			else if (low == "sched_t7")   mask |= EditGroupBit(EditGroup::SchedT7);
			else if (low == "sched")      mask |= EditGroupBit(EditGroup::SchedT4) | EditGroupBit(EditGroup::SchedT5) |
			                                      EditGroupBit(EditGroup::SchedT6) | EditGroupBit(EditGroup::SchedT7);
			else if (low == "stride_t6")  mask |= EditGroupBit(EditGroup::StrideT6);
			else if (low == "tensor_fmt") mask |= EditGroupBit(EditGroup::TensorFmt);
			else if (low == "graph")      mask |= EditGroupBit(EditGroup::Graph);
			else if (low == "all")        mask |= AllEditGroupsMask;
			else if (unknownOut)          unknownOut->push_back(std::string(tok));
		}
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	return mask;
}

inline bool IsGroupSkipped(uint32_t skipMask, EditGroup g) noexcept
{
	return (skipMask & EditGroupBit(g)) != 0u;
}

struct AddressRange
{
	uintptr_t begin{ 0 };
	uintptr_t end{ 0 };
	std::string tag;
};

inline const AddressRange* FindOverlappingRange(const std::vector<AddressRange>& ranges,
                                                uintptr_t address, size_t size) noexcept
{
	if (size == 0u || address > UINTPTR_MAX - size)
		return nullptr;
	const uintptr_t editEnd = address + size;
	for (const auto& r : ranges)
	{
		if (r.end > r.begin && address < r.end && r.begin < editEnd)
			return &r;
	}
	return nullptr;
}

inline std::string FormatSharedEditEvent(EditGroup group, unsigned tableIdx, std::string_view key,
                                         uint32_t fieldOffset, std::string_view ownerTag, bool cowApplied)
{
	std::string out;
	out.reserve(128u);
	out += "\"group\":\"";
	out += EditGroupName(group);
	out += "\",\"table\":";
	out += std::to_string(tableIdx);
	out += ",\"key\":\"";
	out += key;
	out += "\",\"field\":";
	out += std::to_string(fieldOffset);
	out += ",\"owner\":\"";
	out += ownerTag;
	out += "\",\"cow\":";
	out += (cowApplied ? "true" : "false");
	return out;
}

} // namespace xefg_model_port
