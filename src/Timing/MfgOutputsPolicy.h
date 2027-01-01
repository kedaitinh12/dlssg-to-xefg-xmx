#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// From 3x on Direct3D 12: where the generated frames of a set are written, for the log, and when this mod's composition may write one into the game's
// picture itself. No Win32 or D3D12 here, so that CI on Linux runs it.
//
// After LogOutputs, DirectOutputUsable and GameOutput of Valarck's dlssg-to-xefg (build 131, GPL-3.0). See NOTICE.md.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace xefg_mfg_outputs
{

// ---- The composition into the game's picture ---------------------------------------------------------------------------------------------
//
// XeFG always gets a texture of the mod's. Only a composition of the mod's own writes the game's picture, and says so. What nobody has said is copied
// there as before, so nothing that was in it stays on the screen.

struct GameOutput
{
	uint32_t frameCount = 1u;    // generated ones between two of the game's
	bool vulkan = false;         // vkd3d-proton's device, where the mod's lists are others
	bool at2x = false;           // at 2x as well: on native Vulkan, where XeFG itself never writes the game's picture
	bool on = true;              // the option
	bool xefgWritesIt = false;   // the old way, for this frame
	bool has = false;
	bool uav = false;            // it can be written by a shader, has one sample and no layout of its own
	bool sameFormat = false;     // as the mod's texture, which XeFG made its own view for
	bool sameSize = false;
	bool isTheRealOne = false;   // the same texture as the game's real frame goes to
	bool isAnInput = false;      // or as one that the composition reads
	bool partOnly = false;       // XeFG's part of it isn't all of it
};

constexpr const char* CheckGameOutput(const GameOutput& in) noexcept
{
	if (!in.on)
		return "off_in_menu";
	if (in.vulkan)
		return "vulkan";
	if (in.frameCount <= 1u && !in.at2x)
		return "not_at_2x";
	if (in.xefgWritesIt)
		return "xefg_writes_it";
	if (!in.has || !in.uav)
		return "no_uav";
	if (!in.sameFormat)
		return "other_format";
	if (!in.sameSize)
		return "other_size";
	if (in.isTheRealOne || in.isAnInput)
		return "used_otherwise";
	if (in.partOnly)
		return "part_only";
	return "ok";
}

inline std::atomic<const char*> gReason{ "not_run" }; // CheckGameOutput's for the last generated frame, for the menu
inline std::atomic<const char*> gVulkanReason{ "not_run" }; // native Vulkan's own (VulkanRuntime.cpp), and how many went without the copy
inline std::atomic<uint64_t> gVulkanFrames{ 0u };

// ---- The log -------------------------------------------------------------------------------------------------------------------------------

inline constexpr uint32_t kSets = 4u;     // so many sets after each change of the multiplier,
inline constexpr uint32_t kChanges = 16u; // for so many changes,
inline constexpr uint32_t kOthers = 32u;  // and after those a set that was written in another way than the last one in the log, so many times

enum class How : uint8_t
{
	Copied, // the mod's texture is copied there
	Xefg,   // XeFG wrote it itself (MfgDirectOutput)
	Own,    // the mod's composition did (ComposeIntoOutput)
	Later,  // after the command list, by a route that isn't Direct3D 12's
	Real,   // it shows the game's real frame
	Left,   // nothing was written: what was there stays
};

constexpr const char* HowName(How how) noexcept
{
	switch (how)
	{
	case How::Copied: return "copied";
	case How::Xefg:   return "xefg";
	case How::Own:    return "own";
	case How::Later:  return "later";
	case How::Real:   return "real";
	default:          return "left";
	}
}

// The game's pictures by letters. An old picture between the new ones can also come from one that isn't given, or given twice
class Log
{
public:
	// One generated frame, in the order they come in. True: line is a set's
	bool Frame(uintptr_t output, uintptr_t real, uint32_t index, uint32_t count, How how, std::string& line)
	{
		bool full = false;
		if (index <= 1u)
		{
			full = Take(line, false); // the one before stopped halfway
			if (std::exchange(last_, count) != count)
			{
				sets_ = 0u;
				changes_ += count > 1u ? 1u : 0u;
				seen_.clear();
				known_ = 0u;
			}
		}
		if (count < 2u || changes_ == 0u || changes_ > kChanges || (sets_ >= kSets && others_ >= kOthers) || places_ == set_.size())
			return full;
		set_[places_++] = { output, real, index, how };
		return !full && index == count ? Take(line, true) : full;
	}

private:
	struct Place
	{
		uintptr_t output = 0u, real = 0u;
		uint32_t index = 0u;
		How how = How::Copied;
	};

	bool Take(std::string& line, bool whole)
	{
		const uint32_t places = std::exchange(places_, 0u);
		if (places == 0u)
			return false;
		uint32_t ways = 1u;
		for (uint32_t i = 0u; i < places; ++i)
			ways = ways * 8u + static_cast<uint32_t>(set_[i].how);
		++sets_;
		if (sets_ > kSets && (ways == known_ || others_++ >= kOthers))
			return false;
		known_ = ways;
		line = "mfg_outputs {\"mult\":" + std::to_string(last_ + 1u) + ",\"set\":" + std::to_string(sets_) + ",\"whole\":" + (whole ? "true" : "false") +
			",\"frames\":\"";
		for (uint32_t i = 0u; i < places; ++i)
		{
			const Place& p = set_[i];
			line += (i ? ", " : "") + std::to_string(p.index) + ' ' + Letter(p.output) + ' ' + HowName(p.how);
			if (p.real != 0u)
				line += " (real " + Letter(p.real) + ")";
		}
		line += "\"}";
		return true;
	}

	std::string Letter(uintptr_t picture)
	{
		if (picture == 0u)
			return "none";
		const size_t at = static_cast<size_t>(std::find(seen_.begin(), seen_.end(), picture) - seen_.begin());
		if (at == seen_.size())
			seen_.push_back(picture);
		return at < 26u ? std::string(1u, static_cast<char>('A' + at)) : std::to_string(at);
	}

	std::array<Place, 8> set_{};
	uint32_t places_ = 0u;
	std::vector<uintptr_t> seen_; // only compared
	uint32_t last_ = 0u, sets_ = 0u, changes_ = 0u, others_ = 0u;
	uint32_t known_ = 0u; // how the last set in the log was written
};

} // namespace xefg_mfg_outputs
