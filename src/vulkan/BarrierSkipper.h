#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// P1-B (W3): Pure barrier-skipping state machine ported from Delta-FG DeltaWaits.h (Build 62, GPL-3.0).
// Defers barriers between independent compute/transfer passes inside an xvk CommandList recording
// and emits a widened barrier right before the first pass that shares memory with prior passes
// (where at least one side writes), or on any unknown/external/copy/clear/query/close boundary.

#include <cstdint>
#include <vector>

namespace xvk_waits
{

struct Memory
{
	uint64_t handle = 0;        // VkBuffer or VkImage handle (views of parts count as whole)
	const void* heap = nullptr; // placed resources, nullptr for dedicated memory
	uint64_t offset = 0;        // offset in heap
	uint64_t size = 0;          // byte size in heap
	bool write = false;
};

struct BarrierSkipper
{
	bool on = false;
	bool pending = false;        // a barrier was requested since the last emitted barrier
	bool unknown = true;         // something was recorded since the last barrier with unknown memory
	std::vector<Memory> used;    // memory touched since the last emitted barrier
	uint32_t asked = 0;          // since Begin: barriers remembered
	uint32_t skipped = 0;        // since Begin: passes recorded while a barrier was pending

	void Begin(bool enable) noexcept
	{
		on = enable;
		pending = false;
		asked = 0;
		skipped = 0;
		used.clear();
		unknown = true;
	}

	// A barrier was emitted covering everything before it.
	void Recorded() noexcept
	{
		pending = false;
		unknown = false;
		used.clear();
	}

	void Unknown() noexcept
	{
		unknown = true;
	}

	// Nothing was recorded since the last emitted barrier, which waits for all before it: another one has nothing left to wait for. Two come one after
	// another where a kernel launch or a pass of the mod's takes the place of several of XeFG's passes (Valarck82/Delta-FG, v24)
	bool Settled() const noexcept
	{
		return on && !unknown && !pending && used.empty();
	}

	// A deferrable barrier is requested. Returns true if it can be deferred.
	bool Defer() noexcept
	{
		if (!on || unknown)
			return false;
		if (!pending)
			++asked;
		pending = true;
		return true;
	}

	static bool Shares(const Memory& a, const Memory& b) noexcept
	{
		if (!a.write && !b.write)
			return false;
		if (a.handle != 0 && a.handle == b.handle)
			return true;
		return a.heap && a.heap == b.heap &&
			a.offset < (b.offset + b.size) && b.offset < (a.offset + a.size);
	}

	// True if a pass touching `next` must wait for the pending deferred barrier.
	bool Needed(const std::vector<Memory>& next) const noexcept
	{
		if (!pending)
			return false;
		for (const auto& a : used)
		{
			for (const auto& b : next)
			{
				if (Shares(a, b))
					return true;
			}
		}
		return false;
	}

	// Record a pass after settling any needed barrier.
	void Add(const std::vector<Memory>& next)
	{
		if (!on)
			return;
		if (pending)
			++skipped;
		used.insert(used.end(), next.begin(), next.end());
	}
};

// Widened barrier mask constants (P1-B §2.3) so a narrower xvk transition barrier never leaves
// a subsequent deferred barrier unsynchronized.
struct BarrierMasks
{
	uint64_t srcStage = 0;
	uint64_t dstStage = 0;
	uint64_t srcAccess = 0;
	uint64_t dstAccess = 0;
};

inline constexpr uint64_t kWidenStageCompute = 1ull << 11;   // VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
inline constexpr uint64_t kWidenStageAllTransfer = 1ull << 12; // VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
inline constexpr uint64_t kWidenAccessShaderStorageRead = 1ull << 33; // VK_ACCESS_2_SHADER_STORAGE_READ_BIT
inline constexpr uint64_t kWidenAccessShaderStorageWrite = 1ull << 34; // VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
inline constexpr uint64_t kWidenAccessShaderSampledRead = 1ull << 32; // VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
inline constexpr uint64_t kWidenAccessUniformRead = 1ull << 3; // VK_ACCESS_2_UNIFORM_READ_BIT
inline constexpr uint64_t kWidenAccessTransferRead = 1ull << 11; // VK_ACCESS_2_TRANSFER_READ_BIT
inline constexpr uint64_t kWidenAccessTransferWrite = 1ull << 12; // VK_ACCESS_2_TRANSFER_WRITE_BIT

inline constexpr BarrierMasks WidenBarrierMasks(BarrierMasks m) noexcept
{
	m.srcStage |= kWidenStageCompute | kWidenStageAllTransfer;
	m.dstStage |= kWidenStageCompute | kWidenStageAllTransfer;
	m.srcAccess |= kWidenAccessShaderStorageWrite | kWidenAccessTransferWrite;
	m.dstAccess |= kWidenAccessShaderStorageRead | kWidenAccessShaderStorageWrite |
		kWidenAccessShaderSampledRead | kWidenAccessUniformRead |
		kWidenAccessTransferRead | kWidenAccessTransferWrite;
	return m;
}

} // namespace xvk_waits
