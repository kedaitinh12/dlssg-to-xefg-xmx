#pragma once
// SPDX-License-Identifier: GPL-3.0-only
//
// How XeFG spaces its waits in Direct3D 12. The graphics card finishes its work at every call of ResourceBarrier, so several calls between two kernels cost more than one call with all of them.
// d4r collects DLSS-G's (fg/dlssg/host/cubin_d3d12.cpp, holdBarriers, Copyright 2026 itchyfeetleech, project dlssg-amd, GPL-3.0-only, whose rule for what could wait is used here) and gained
// 2.5 to 3.2 %. This only counts what the same would save with XeFG.

#include <cstdint>
#include <string>
#include <vector>

namespace xefg_barriers
{

// Like D3D12's, so that it can be tested without Windows
constexpr uint32_t kUnorderedAccess = 0x8u, kNonPixelShader = 0x40u, kPixelShader = 0x80u;

struct Change
{
	const void* resource = nullptr; // nullptr: an unordered access barrier
	uint32_t part = 0;
	uint32_t before = 0, after = 0;
	bool plain = true; // not split, not aliasing
};

// Only between what shaders read and write: no copy, clear or draw can be waiting for it
inline bool ShaderOnly(const Change& c) noexcept
{
	constexpr uint32_t ok = kUnorderedAccess | kNonPixelShader | kPixelShader;
	return c.plain && (!c.resource || (c.before && c.after && !(c.before & ~ok) && !(c.after & ~ok)));
}

class Count
{
public:
	// A kernel, or other work that reads or writes
	void Work() noexcept
	{
		++work_;
		waits_ = false;
		held_.clear();
	}

	void Call(const std::vector<Change>& changes)
	{
		++calls_;
		changes_ += static_cast<uint32_t>(changes.size());
		bool mayWait = true;
		for (const Change& c : changes)
			mayWait = mayWait && ShaderOnly(c);
		if (!mayWait)
		{
			// Around a copy, which isn't seen here: it can't be moved, and those before it have to be recorded first
			++fixed_;
			waits_ = false;
			held_.clear();
			return;
		}
		saved_ += waits_;
		waits_ = true;
		for (const Change& c : changes)
		{
			if (!c.resource)
				continue;
			auto same = held_.begin();
			while (same != held_.end() && (same->resource != c.resource || same->part != c.part))
				++same;
			if (same == held_.end() || same->after != c.before)
				held_.push_back(c);
			else if (same->before == c.after)
			{
				++back_;
				held_.erase(same);
			}
			else
				same->after = c.after;
		}
	}

	uint32_t Kernels() const noexcept { return work_; }
	uint32_t Calls() const noexcept { return calls_; }
	uint32_t Saved() const noexcept { return saved_; } // calls that could have been one with the call before them
	uint32_t Back() const noexcept { return back_; }   // changes that were taken back before anything used them
	uint32_t Fixed() const noexcept { return fixed_; }

	std::string Text() const
	{
		return "\"kernels\":" + std::to_string(work_) + ",\"calls\":" + std::to_string(calls_) + ",\"barriers\":" + std::to_string(changes_) +
			",\"calls_right_after_another\":" + std::to_string(saved_) + ",\"changes_taken_back\":" + std::to_string(back_) + ",\"calls_around_copies\":" + std::to_string(fixed_);
	}

private:
	uint32_t work_ = 0, calls_ = 0, changes_ = 0, saved_ = 0, back_ = 0, fixed_ = 0;
	bool waits_ = false; // a call was recorded since the last work
	std::vector<Change> held_;
};

} // namespace xefg_barriers
