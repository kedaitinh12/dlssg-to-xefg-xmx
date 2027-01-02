#pragma once
// SPDX-License-Identifier: GPL-3.0-only
//
// How XeFG spaces its waits in Direct3D 12. The graphics card finishes its work at every call of ResourceBarrier, so several calls between two kernels cost more than one call with all of them.
// XeFG makes two for each kernel, one for the access and one for the states: 97 calls for the 46 kernels of a frame with the XMX model, on WARP.
// Count tells how many could go together, and Held puts them together, as d4r does with DLSS-G's (fg/dlssg/host/cubin_d3d12.cpp, holdBarriers and flushHeld, Copyright 2026 itchyfeetleech,
// project dlssg-amd, GPL-3.0-only), which gained it 2.5 to 3.2 % on an RX 9070 XT. They wait for the next kernel's descriptors, or for anything else that is recorded, and go before it in one call.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xefg_barriers
{

// Like D3D12's, so that it can be tested without Windows
constexpr uint32_t kUnorderedAccess = 0x8u, kNonPixelShader = 0x40u, kPixelShader = 0x80u;

struct Change
{
	const void* resource = nullptr; // nullptr: an unordered access barrier, for the resource below or for all
	const void* access = nullptr;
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

// The ones that wait. They go in the order in which they came
class Held
{
public:
	static constexpr size_t kMost = 48u;

	// Whether it can go into the same call as those that wait. If not, they have to go first
	bool Fits(const Change& c) const noexcept
	{
		if (count_ == kMost)
			return false;
		for (size_t i = 0u; c.resource && i < count_; ++i)
			if (list_[i].resource == c.resource && (list_[i].part != c.part || list_[i].after != c.before))
				return false;
		return true;
	}
	void Add(const Change& c) noexcept
	{
		if (!c.resource)
			return Access(c.access);
		for (size_t i = 0u; i < count_; ++i)
		{
			Change& was = list_[i];
			if (was.resource != c.resource)
				continue;
			if (was.before != c.after)
			{
				was.after = c.after;
				return;
			}
			// Back to what it was, and nothing has used it in between. What was written has to be there all the same
			for (size_t k = i + 1u; k < count_; ++k)
				list_[k - 1u] = list_[k];
			--count_;
			return Access(c.resource);
		}
		list_[count_++] = c;
	}
	bool Empty() const noexcept { return count_ == 0u; }
	size_t Size() const noexcept { return count_; }
	const Change& At(size_t i) const noexcept { return list_[i]; }
	void Clear() noexcept { count_ = 0u; }

private:
	void Access(const void* of) noexcept
	{
		for (size_t i = 0u; i < count_; ++i)
			if (!list_[i].resource && (!list_[i].access || list_[i].access == of))
				return;
		list_[count_] = {};
		list_[count_++].access = of;
	}

	std::array<Change, kMost> list_{};
	size_t count_ = 0u;
};

inline std::atomic_bool gOn{ false };        // SkipWaits of the ini and the menu
inline std::atomic_bool gSuspended{ false }; // the A/B measurement's side without it
inline std::atomic_uint32_t gAsked{ 0u }, gRecorded{ 0u }; // calls of the last generated frame: XeFG's, and what became of them. 0: none was collected

} // namespace xefg_barriers
