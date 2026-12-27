#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// Pure platform-independent policy for D3D12 ColumnSplat (DX12 r2 Spec §3.2-§3.3):
//   - RTS0 v1.0/v1.1 descriptor table parser from DXBC bytecode
//   - 8-Execute learning mode (other_reader / splat_shared / unknown_reader)
//   - Per-Execute splat state machine (Idle -> Cleared -> Splatted -> Bound -> Committed | Dropped)
//   - CheckSplat exact reason priority order
//   - Mid-flight other-reader fallback to `both` mode (2x in one context -> other_reader)
//   - Session-level stale_splat guard
// Built and tested on Linux with ASan/UBSan without Windows headers.

#include "OpticalD3d12Policy.h"

#include <array>
#include <cstdint>
#include <cstring>

namespace D3d12ColumnPolicy
{
	inline constexpr uint32_t kLearnExecutes = 8u;
	inline constexpr uint32_t kMaxRts0Ranges = 64u;
	inline constexpr uint32_t kBothFallbackLimitPerContext = 2u;

	inline constexpr uint64_t StockSplatBytes(uint32_t w, uint32_t h) noexcept
	{
		return static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 8ull;
	}

	inline constexpr uint64_t ColumnSplatBytes(uint32_t w, uint32_t h) noexcept
	{
		return static_cast<uint64_t>(w + 1u) * static_cast<uint64_t>(h) * 8ull;
	}

	// Of the splat by columns, which goes by 16x8
	inline constexpr void SplatDispatchGroups(uint32_t w, uint32_t h, uint32_t& outGx, uint32_t& outGy) noexcept
	{
		outGx = (w + 15u) / 16u;
		outGy = (h + 7u) / 8u;
	}

	// The least of XeFG's own, which goes by 8x8
	inline constexpr void StockSplatDispatchGroups(uint32_t w, uint32_t h, uint32_t& outGx, uint32_t& outGy) noexcept
	{
		outGx = (w + 7u) / 8u;
		outGy = (h + 7u) / 8u;
	}

	// Uniquely identifies XeFG's splat buffer view (resource pointer + byte offset).
	struct SplatBufferKey
	{
		uint64_t resource = 0;
		uint64_t byteOffset = 0;

		bool Valid() const noexcept { return resource != 0; }
		bool operator==(const SplatBufferKey& o) const noexcept { return resource == o.resource && byteOffset == o.byteOffset; }
		bool operator!=(const SplatBufferKey& o) const noexcept { return !(*this == o); }
	};

	// --- RTS0 descriptor table parser (DX12 r2 §3.2) ---
	// Extracts exact SRV/UAV descriptor table ranges from DXBC RTS0 without guessing table lengths.
	struct Rts0DescriptorRange
	{
		uint8_t paramIndex = 0;     // root parameter index
		uint8_t rangeType = 0;      // 0 = SRV, 1 = UAV
		uint32_t baseRegister = 0;
		uint32_t registerSpace = 0;
		uint32_t numDescriptors = 0;
		uint32_t offsetInTable = 0; // resolved offset from start of descriptor table
	};

	struct Rts0TableLayout
	{
		bool valid = false;
		bool hasUnboundedOrOverflow = false;
		uint32_t paramCount = 0;
		uint32_t rangeCount = 0;
		std::array<Rts0DescriptorRange, kMaxRts0Ranges> ranges{};
	};

	inline uint32_t ReadU32Le(const uint8_t* p) noexcept
	{
		uint32_t v = 0;
		std::memcpy(&v, p, sizeof(v));
		return v;
	}

	inline Rts0TableLayout ParseRts0Bytes(const uint8_t* rts, size_t len) noexcept
	{
		Rts0TableLayout out{};
		if (!rts || len < 24u)
			return out;

		const uint32_t ver = ReadU32Le(rts + 0u);
		const uint32_t numParams = ReadU32Le(rts + 4u);
		const uint32_t paramsOff = ReadU32Le(rts + 8u);
		if (ver != 1u && ver != 2u)
			return out;
		if (numParams > 64u)
		{
			out.hasUnboundedOrOverflow = true;
			return out;
		}
		if (static_cast<uint64_t>(paramsOff) + static_cast<uint64_t>(numParams) * 12ull > len)
			return out;

		out.valid = true;
		out.paramCount = numParams;
		const uint32_t rangeStride = (ver == 2u) ? 24u : 20u;

		for (uint32_t p = 0; p < numParams; ++p)
		{
			const size_t pBase = static_cast<size_t>(paramsOff) + static_cast<size_t>(p) * 12u;
			const uint32_t ptype = ReadU32Le(rts + pBase + 0u);
			const uint32_t poff = ReadU32Le(rts + pBase + 8u);
			if (ptype != 0u) // 0 = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE
				continue;
			if (static_cast<uint64_t>(poff) + 8ull > len)
			{
				out.valid = false;
				return out;
			}
			const uint32_t numRanges = ReadU32Le(rts + poff + 0u);
			const uint32_t rangesOff = ReadU32Le(rts + poff + 4u);
			if (static_cast<uint64_t>(rangesOff) + static_cast<uint64_t>(numRanges) * rangeStride > len)
			{
				out.valid = false;
				return out;
			}

			uint32_t runningOffset = 0u;
			for (uint32_t r = 0; r < numRanges; ++r)
			{
				const size_t rBase = static_cast<size_t>(rangesOff) + static_cast<size_t>(r) * rangeStride;
				const uint32_t rtype = ReadU32Le(rts + rBase + 0u);
				const uint32_t ndesc = ReadU32Le(rts + rBase + 4u);
				const uint32_t breg = ReadU32Le(rts + rBase + 8u);
				const uint32_t space = ReadU32Le(rts + rBase + 12u);
				const uint32_t rawOff = ReadU32Le(rts + rBase + (ver == 2u ? 20u : 16u));

				const uint32_t resolvedOff = (rawOff == 0xFFFFFFFFu) ? runningOffset : rawOff;
				if (ndesc == 0xFFFFFFFFu || ndesc > 4096u || resolvedOff > 65536u)
				{
					out.hasUnboundedOrOverflow = true;
					return out;
				}
				runningOffset = resolvedOff + ndesc;

				// Only SRV (0) and UAV (1) ranges can read/write a buffer resource.
				if (rtype == 0u || rtype == 1u)
				{
					if (out.rangeCount >= kMaxRts0Ranges)
					{
						out.hasUnboundedOrOverflow = true;
						return out;
					}
					Rts0DescriptorRange& dst = out.ranges[out.rangeCount++];
					dst.paramIndex = static_cast<uint8_t>(p);
					dst.rangeType = static_cast<uint8_t>(rtype);
					dst.baseRegister = breg;
					dst.registerSpace = space;
					dst.numDescriptors = ndesc;
					dst.offsetInTable = resolvedOff;
				}
			}
		}
		return out;
	}

	inline Rts0TableLayout ParseDxbcRts0Tables(const uint8_t* dxbc, size_t size) noexcept
	{
		Rts0TableLayout out{};
		if (!dxbc || size < 32u)
			return out;
		if (std::memcmp(dxbc, "DXBC", 4u) != 0)
			return out;
		const uint32_t chunkCount = ReadU32Le(dxbc + 28u);
		if (chunkCount > 256u)
			return out;
		if (32ull + static_cast<uint64_t>(chunkCount) * 4ull > size)
			return out;

		for (uint32_t i = 0; i < chunkCount; ++i)
		{
			const uint32_t off = ReadU32Le(dxbc + 32u + static_cast<size_t>(i) * 4u);
			if (static_cast<uint64_t>(off) + 8ull > size)
				continue;
			if (std::memcmp(dxbc + off, "RTS0", 4u) == 0)
			{
				const uint32_t clen = ReadU32Le(dxbc + off + 4u);
				if (static_cast<uint64_t>(off) + 8ull + clen <= size)
					return ParseRts0Bytes(dxbc + off + 8u, clen);
				return out;
			}
		}
		return out;
	}

	// --- Learning & Splat State Machine (DX12 r2 §3.2-§3.3) ---
	enum class LearnState : uint8_t
	{
		Learning = 0,
		Learned = 1,
		Disabled = 2,
	};

	enum class SplatState : uint8_t
	{
		Idle = 0,
		Cleared = 1,
		Splatted = 2,
		Bound = 3,
		Committed = 4,
		Dropped = 5,
	};

	struct SplatCheckInputs
	{
		bool featureEnabled = false;     // ColumnSplatD3D12 or SharpMotion enabled
		bool suspended = false;          // M1 suspend flag (latched at frame boundary)
		bool opticalActive = false;      // W1d enabled & not disabled
		bool programsReady = false;      // D12SplatClear + D12SplatInverted/Standard + D12MotionMapColumns loaded
		bool paddedSplatActive = false;  // splatPaddedReplacement active on 4000B
		uint32_t pushWordCount = 0;      // root constant words provided (need >= 8)
		uint32_t inW = 0, inH = 0;       // w[0], w[1]
		uint32_t outW = 0, outH = 0;     // w[2], w[3]
		SplatBufferKey key{};            // u0 buffer resource + offset
		uint32_t groupX = 0, groupY = 0, groupZ = 0;
		bool ringHasSlot = true;         // whether a slot is already acquired or available
	};

	struct CheckResult
	{
		bool ok = false;
		const char* reason = "unknown";
	};

	struct ClearAction
	{
		bool replace = false;
		uint32_t slot = 0;
		OpticalD3d12Policy::DispatchArgs clearStockArgs{};
		OpticalD3d12Policy::DispatchArgs clearColsArgs{};
		uint64_t stockClearBytes = 0;
		uint64_t colClearBytes = 0;
		const char* reason = "skip";
	};

	struct SplatAction
	{
		bool replace = false;
		uint32_t slot = 0;
		OpticalD3d12Policy::DispatchArgs splatStockArgs{};
		OpticalD3d12Policy::DispatchArgs splatColsArgs{};
		const char* reason = "skip";
	};

	struct WarpSplatAction
	{
		bool useColumnsMotionMap = false;
		uint32_t slot = ~0u;
		bool staleSplatTripped = false;
		const char* reason = "stock";
	};

	class ColumnSplatTracker
	{
	public:
		void ResetAll() noexcept
		{
			learnState_ = LearnState::Learning;
			learnReason_ = "learning";
			cleanExecutes_ = 0u;
			learnedKey_ = {};
			learnedW_ = 0u;
			learnedH_ = 0u;
			bothCountInContext_ = 0u;
			sessionDisabled_ = false;
			sessionReason_ = "ok";
			splatStale_ = false;
			splatStaleKey_ = {};
			ResetExecuteState();
			columnsCount_ = 0u;
			stockCount_ = 0u;
			bothCount_ = 0u;
			lastReason_ = "none";
		}

		// Context changed: re-learn from scratch, keep session-level stale_splat guard.
		void OnContextChanged() noexcept
		{
			learnState_ = LearnState::Learning;
			learnReason_ = "learning";
			cleanExecutes_ = 0u;
			learnedKey_ = {};
			learnedW_ = 0u;
			learnedH_ = 0u;
			bothCountInContext_ = 0u;
			splatStale_ = false;
			splatStaleKey_ = {};
			ResetExecuteState();
		}

		void BeginExecute(bool suspended) noexcept
		{
			ResetExecuteState();
			inExecute_ = true;
			suspendedThisExec_ = suspended;
		}

		// Record any clear of a buffer UAV during Execute (used for both learning and replacement).
		ClearAction OnClearUavUint(
			SplatBufferKey key,
			bool allZeroValues,
			uint32_t numRects,
			uint64_t viewByteOffset,
			uint64_t clearBytes,
			bool featureEnabled,
			bool opticalActive,
			bool programsReady,
			OpticalD3d12Policy::SlotRing& ring,
			uint64_t completedFence) noexcept
		{
			ClearAction act{};
			if (!inExecute_ || !key.Valid())
				return act;

			// Track clear for learning mode
			if (allZeroValues && numRects == 0u && viewByteOffset == 0ull)
			{
				sawClearThisExec_ = true;
				clearKeyThisExec_ = key;
				clearBytesThisExec_ = clearBytes;
				// If stock clear runs directly (not replaced), XeFG's splat buffer is fresh again.
				if (splatStale_ && key == splatStaleKey_)
					splatStale_ = false;
			}

			if (!featureEnabled || suspendedThisExec_ || !opticalActive || !programsReady || sessionDisabled_)
				return act;
			if (learnState_ != LearnState::Learned)
				return act;
			if (!allZeroValues || numRects != 0u || viewByteOffset != 0ull)
				return act;
			if (key != learnedKey_)
				return act;
			const uint64_t stockBytes = StockSplatBytes(learnedW_, learnedH_);
			if (clearBytes < stockBytes || stockBytes == 0ull)
				return act;
			if (state_ != SplatState::Idle)
				return act;

			uint32_t slot = 0u;
			if (!ring.Acquire(completedFence, slot))
			{
				lastReason_ = "ring_full";
				act.reason = "ring_full";
				return act;
			}

			uint32_t sGx = 0, sGy = 0, cGx = 0, cGy = 0;
			uint32_t dummyC[12]{};
			OpticalD3d12Policy::PackD3d12SplatClearConstants(clearBytes, sGx, sGy, dummyC);
			const uint64_t colBytes = ColumnSplatBytes(learnedW_, learnedH_);
			OpticalD3d12Policy::PackD3d12SplatClearConstants(colBytes, cGx, cGy, dummyC);

			const OpticalD3d12Policy::DispatchArgs stockArgs{sGx, sGy, 1u};
			const OpticalD3d12Policy::DispatchArgs colArgs{cGx, cGy, 1u};
			ring.WriteClearInitial(slot, stockArgs);

			activeSlot_ = slot;
			hasActiveSlot_ = true;
			armedClearStockArgs_ = stockArgs;
			armedClearColsArgs_ = colArgs;
			state_ = SplatState::Cleared;

			act.replace = true;
			act.slot = slot;
			act.clearStockArgs = stockArgs;
			act.clearColsArgs = colArgs;
			act.stockClearBytes = clearBytes;
			act.colClearBytes = colBytes;
			act.reason = "ok";
			return act;
		}

		// Exact priority order per DX12 r2 §3.3:
		// off, suspended, no_optical, no_program, learning, <learn reason>,
		// padded_splat, push_size, grid_scale, not_learned, not_cleared, groups, ring_full, ok.
		CheckResult CheckSplat(const SplatCheckInputs& in) const noexcept
		{
			if (!in.featureEnabled)
				return {false, "off"};
			if (in.suspended)
				return {false, "suspended"};
			if (!in.opticalActive)
				return {false, "no_optical"};
			if (!in.programsReady)
				return {false, "no_program"};
			if (sessionDisabled_)
				return {false, sessionReason_};
			if (learnState_ == LearnState::Learning)
				return {false, "learning"};
			if (learnState_ == LearnState::Disabled)
				return {false, learnReason_};
			if (in.paddedSplatActive)
				return {false, "padded_splat"};
			if (in.pushWordCount < 8u)
				return {false, "push_size"};
			if (in.inW == 0u || in.inH == 0u || in.inW != in.outW || in.inH != in.outH)
				return {false, "grid_scale"};
			if (!in.key.Valid() || in.key != learnedKey_ || in.outW != learnedW_ || in.outH != learnedH_)
				return {false, "not_learned"};
			if (state_ != SplatState::Cleared || !hasActiveSlot_)
				return {false, "not_cleared"};
			uint32_t needX = 0, needY = 0;
			StockSplatDispatchGroups(in.outW, in.outH, needX, needY);
			if (in.groupX < needX || in.groupY < needY || in.groupZ != 1u)
				return {false, "groups"};
			if (!in.ringHasSlot)
				return {false, "ring_full"};
			return {true, "ok"};
		}

		SplatAction OnSplatDispatch(
			const SplatCheckInputs& in,
			OpticalD3d12Policy::SlotRing& ring) noexcept
		{
			SplatAction act{};
			if (!inExecute_)
				return act;

			sawSplatThisExec_ = true;
			splatKeyThisExec_ = in.key;
			splatWThisExec_ = in.outW;
			splatHThisExec_ = in.outH;

			// If grid or key changed while Learned, reset learning per §3.2
			if (learnState_ == LearnState::Learned && in.key.Valid() && in.outW > 0u && in.outH > 0u)
			{
				if (in.key != learnedKey_ || in.outW != learnedW_ || in.outH != learnedH_)
				{
					learnState_ = LearnState::Learning;
					learnReason_ = "learning";
					cleanExecutes_ = 0u;
					learnedKey_ = in.key;
					learnedW_ = in.outW;
					learnedH_ = in.outH;
					state_ = SplatState::Dropped;
				}
			}
			else if (learnState_ == LearnState::Learning && in.key.Valid() && in.outW > 0u && in.outH > 0u)
			{
				if (!learnedKey_.Valid())
				{
					learnedKey_ = in.key;
					learnedW_ = in.outW;
					learnedH_ = in.outH;
				}
				else if (in.key != learnedKey_ || in.outW != learnedW_ || in.outH != learnedH_)
				{
					cleanExecutes_ = 0u;
					learnedKey_ = in.key;
					learnedW_ = in.outW;
					learnedH_ = in.outH;
				}
			}

			// If stock splat runs (not replaced), XeFG's splat buffer is fresh again.
			if (splatStale_ && in.key == splatStaleKey_)
				splatStale_ = false;

			const CheckResult chk = CheckSplat(in);
			lastReason_ = chk.reason;
			act.reason = chk.reason;
			if (!chk.ok)
			{
				if (state_ == SplatState::Cleared)
					state_ = SplatState::Dropped;
				++stockCount_;
				return act;
			}

			const OpticalD3d12Policy::DispatchArgs splatArgs{in.groupX, in.groupY, in.groupZ};
			OpticalD3d12Policy::DispatchArgs colsArgs{0u, 0u, 1u};
			SplatDispatchGroups(in.outW, in.outH, colsArgs.x, colsArgs.y);
			ring.WriteSplatInitial(activeSlot_, splatArgs);
			armedSplatStockArgs_ = splatArgs;
			armedSplatColsArgs_ = colsArgs;
			state_ = SplatState::Splatted;

			act.replace = true;
			act.slot = activeSlot_;
			act.splatStockArgs = splatArgs;
			act.splatColsArgs = colsArgs;
			act.reason = "ok";
			return act;
		}

		// Called for every non-splat, non-warp dispatch in Execute.
		// `readsSplat`: true if any RTS0-declared SRV/UAV descriptor in this dispatch aliases the splat resource.
		// `unresolvedTable`: true if RTS0 was unparseable/unbounded or descriptor resolution failed.
		void OnOtherDispatch(
			bool readsSplat,
			bool unresolvedTable,
			OpticalD3d12Policy::SlotRing& ring) noexcept
		{
			if (!inExecute_)
				return;

			if (learnState_ == LearnState::Learning)
			{
				if (unresolvedTable)
				{
					learnState_ = LearnState::Disabled;
					learnReason_ = "unknown_reader";
					lastReason_ = "unknown_reader";
					return;
				}
				if (readsSplat)
				{
					learnState_ = LearnState::Disabled;
					learnReason_ = "other_reader";
					lastReason_ = "other_reader";
					return;
				}
				return;
			}

			if (learnState_ == LearnState::Learned && sawSplatThisExec_ && (readsSplat || unresolvedTable))
			{
				if (unresolvedTable)
				{
					learnState_ = LearnState::Disabled;
					learnReason_ = "unknown_reader";
					lastReason_ = "unknown_reader";
					if (state_ == SplatState::Splatted || state_ == SplatState::Bound)
						state_ = SplatState::Dropped;
					return;
				}
				// §3.3: mid-flight other reader -> use `both` mode; 2x in one context -> disable with other_reader.
				++bothCountInContext_;
				bothModeThisExec_ = true;
				if (state_ == SplatState::Committed && hasActiveSlot_)
				{
					ring.SetColumnsBoth(activeSlot_, armedClearStockArgs_, armedClearColsArgs_,
						armedSplatStockArgs_, armedSplatColsArgs_);
					// Stock splat will now run, so XeFG's splat is no longer stale.
					splatStale_ = false;
					++bothCount_;
				}
				else if (state_ == SplatState::Bound || state_ == SplatState::Splatted)
				{
					// Will execute both sides on commit, or stock-only on abandon.
					++bothCount_;
				}
				if (bothCountInContext_ >= kBothFallbackLimitPerContext)
				{
					learnState_ = LearnState::Disabled;
					learnReason_ = "other_reader";
					lastReason_ = "other_reader";
				}
			}
		}

		// §3.3: transition/aliasing/UAV barrier after splat that could allow splat rewrite before warp -> splat_rewritten.
		void OnBarrierAfterSplat(uint64_t resource, bool isAliasing, bool transitionsToUav, bool isInternal) noexcept
		{
			if (isInternal || !inExecute_)
				return;
			if (state_ != SplatState::Splatted)
				return;
			if (isAliasing || (resource != 0ull && resource == learnedKey_.resource && transitionsToUav))
			{
				state_ = SplatState::Dropped;
				lastReason_ = "splat_rewritten";
			}
		}

		// Called when warp (7423) runs. Checks stale_splat and binds `cols` if state == Splatted and t8 matches.
		WarpSplatAction OnWarp(
			SplatBufferKey warpT8Key,
			uint32_t warpSplatW,
			uint32_t warpSplatH) noexcept
		{
			WarpSplatAction act{};
			if (!inExecute_)
				return act;

			sawWarpThisExec_ = true;

			// §3.3: warp reads stale XeFG splat without a splat in this Execute -> disable for rest of session!
			if (splatStale_ && !sawSplatThisExec_ && warpT8Key == splatStaleKey_)
			{
				sessionDisabled_ = true;
				sessionReason_ = "stale_splat";
				lastReason_ = "stale_splat";
				state_ = SplatState::Dropped;
				act.staleSplatTripped = true;
				act.reason = "stale_splat";
				return act;
			}

			// §3.2: during learning, warp without splat in same Execute -> splat_shared.
			if (learnState_ == LearnState::Learning && !sawSplatThisExec_)
			{
				learnState_ = LearnState::Disabled;
				learnReason_ = "splat_shared";
				lastReason_ = "splat_shared";
				act.reason = "splat_shared";
				return act;
			}

			if (state_ == SplatState::Splatted &&
				hasActiveSlot_ &&
				warpT8Key == learnedKey_ &&
				warpSplatW == learnedW_ &&
				warpSplatH == learnedH_)
			{
				state_ = SplatState::Bound;
				act.useColumnsMotionMap = true;
				act.slot = activeSlot_;
				act.reason = "ok";
				return act;
			}

			if (state_ == SplatState::Cleared || state_ == SplatState::Splatted)
				state_ = SplatState::Dropped;
			act.reason = "stock";
			return act;
		}

		// Called when W1d commits after emitting the new composition dispatch.
		void OnOpticalCommit(OpticalD3d12Policy::SlotRing& ring) noexcept
		{
			if (!inExecute_ || state_ != SplatState::Bound || !hasActiveSlot_)
				return;
			if (bothModeThisExec_)
			{
				ring.SetColumnsBoth(activeSlot_, armedClearStockArgs_, armedClearColsArgs_,
					armedSplatStockArgs_, armedSplatColsArgs_);
				splatStale_ = false;
			}
			else
			{
				ring.CommitColumns(activeSlot_, armedClearColsArgs_, armedSplatColsArgs_);
				splatStale_ = true;
				splatStaleKey_ = learnedKey_;
			}
			state_ = SplatState::Committed;
			++columnsCount_;
			lastReason_ = "ok";
		}

		void OnOpticalAbandon() noexcept
		{
			if (state_ == SplatState::Bound || state_ == SplatState::Splatted || state_ == SplatState::Cleared)
			{
				state_ = SplatState::Dropped;
				// Stock clear+splat remain active in slot, so XeFG's splat is fresh.
				if (sawSplatThisExec_ && splatKeyThisExec_ == splatStaleKey_)
					splatStale_ = false;
			}
		}

		void EndExecute() noexcept
		{
			if (!inExecute_)
				return;

			if (learnState_ == LearnState::Learning)
			{
				const uint64_t needBytes = StockSplatBytes(splatWThisExec_, splatHThisExec_);
				const bool cleanOrder = sawClearThisExec_ &&
					sawSplatThisExec_ &&
					sawWarpThisExec_ &&
					clearKeyThisExec_ == splatKeyThisExec_ &&
					needBytes > 0ull &&
					clearBytesThisExec_ >= needBytes;
				if (cleanOrder)
				{
					++cleanExecutes_;
					if (cleanExecutes_ >= kLearnExecutes)
					{
						learnState_ = LearnState::Learned;
						learnReason_ = "ok";
						lastReason_ = "ok";
					}
				}
			}

			if (state_ != SplatState::Committed && sawSplatThisExec_ && splatKeyThisExec_ == splatStaleKey_)
				splatStale_ = false;

			ResetExecuteState();
		}

		LearnState GetLearnState() const noexcept { return learnState_; }
		SplatState GetSplatState() const noexcept { return state_; }
		const char* LearnReason() const noexcept { return learnReason_; }
		const char* LastReason() const noexcept { return lastReason_; }
		bool IsSessionDisabled() const noexcept { return sessionDisabled_; }
		const char* SessionReason() const noexcept { return sessionReason_; }
		bool IsSplatStale() const noexcept { return splatStale_; }
		bool IsBound() const noexcept { return state_ == SplatState::Bound; }
		bool IsCommitted() const noexcept { return state_ == SplatState::Committed; }
		bool HasActiveSlot() const noexcept { return hasActiveSlot_; }
		uint32_t ActiveSlot() const noexcept { return activeSlot_; }
		uint32_t CleanExecutes() const noexcept { return cleanExecutes_; }
		uint32_t LearnedW() const noexcept { return learnedW_; }
		uint32_t LearnedH() const noexcept { return learnedH_; }
		SplatBufferKey LearnedKey() const noexcept { return learnedKey_; }
		uint64_t ColumnsCount() const noexcept { return columnsCount_; }
		uint64_t StockCount() const noexcept { return stockCount_; }
		uint64_t BothCount() const noexcept { return bothCount_; }

		// Used by M1: independent of M1 suspend flag (Spec §7.1)
		bool IsUsableForMeasure() const noexcept
		{
			return !sessionDisabled_ && learnState_ == LearnState::Learned && columnsCount_ >= 1u;
		}

	private:
		void ResetExecuteState() noexcept
		{
			inExecute_ = false;
			suspendedThisExec_ = false;
			state_ = SplatState::Idle;
			hasActiveSlot_ = false;
			activeSlot_ = 0u;
			armedClearStockArgs_ = {};
			armedClearColsArgs_ = {};
			armedSplatStockArgs_ = {};
			armedSplatColsArgs_ = {};
			bothModeThisExec_ = false;
			sawClearThisExec_ = false;
			clearKeyThisExec_ = {};
			clearBytesThisExec_ = 0ull;
			sawSplatThisExec_ = false;
			splatKeyThisExec_ = {};
			splatWThisExec_ = 0u;
			splatHThisExec_ = 0u;
			sawWarpThisExec_ = false;
		}

		LearnState learnState_ = LearnState::Learning;
		const char* learnReason_ = "learning";
		uint32_t cleanExecutes_ = 0u;
		SplatBufferKey learnedKey_{};
		uint32_t learnedW_ = 0u;
		uint32_t learnedH_ = 0u;
		uint32_t bothCountInContext_ = 0u;

		bool sessionDisabled_ = false;
		const char* sessionReason_ = "ok";
		bool splatStale_ = false;
		SplatBufferKey splatStaleKey_{};

		bool inExecute_ = false;
		bool suspendedThisExec_ = false;
		SplatState state_ = SplatState::Idle;
		bool hasActiveSlot_ = false;
		uint32_t activeSlot_ = 0u;
		OpticalD3d12Policy::DispatchArgs armedClearStockArgs_{};
		OpticalD3d12Policy::DispatchArgs armedClearColsArgs_{};
		OpticalD3d12Policy::DispatchArgs armedSplatStockArgs_{};
		OpticalD3d12Policy::DispatchArgs armedSplatColsArgs_{};
		bool bothModeThisExec_ = false;

		bool sawClearThisExec_ = false;
		SplatBufferKey clearKeyThisExec_{};
		uint64_t clearBytesThisExec_ = 0ull;
		bool sawSplatThisExec_ = false;
		SplatBufferKey splatKeyThisExec_{};
		uint32_t splatWThisExec_ = 0u;
		uint32_t splatHThisExec_ = 0u;
		bool sawWarpThisExec_ = false;

		uint64_t columnsCount_ = 0u;
		uint64_t stockCount_ = 0u;
		uint64_t bothCount_ = 0u;
		const char* lastReason_ = "none";
	};

} // namespace D3d12ColumnPolicy
