#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform C0 diagnostic policy for MFG copy measurement (mfg_copies {...})
// and optional 64x64 OutputReal content comparison (XEFG_MFG_COPIES_VERIFY=1).
// Zero Win32/D3D12 dependencies so Linux CI exercises it directly.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace xefg_mfg_copies
{

inline constexpr uint64_t kLogIntervalMs = 10'000ull;
inline constexpr uint32_t kVerifyTileSize = 64u;

struct EvalSample
{
	uint32_t frameIndex = 1u;      // 1-based generated frame index in pair (1..5)
	uint32_t frameCount = 1u;      // generated frames per real frame (1..5)
	bool hasOutputReal = false;
	uintptr_t outputRealPtr = 0u;
	uintptr_t backbufferPtr = 0u;
	bool hasOutput = false;
	bool outputHasUav = false;
	uint32_t outputFormat = 0u;
	bool outputRealHasUav = false;
	uint32_t outputRealFormat = 0u;
	bool didOutputRealCopy = false;
	bool didCaptureCopy = false;
	bool didGeneratedCopy = false;
	uintptr_t outputPtr = 0u;
	bool didDirectFirst = false;
	const char* directFirstReason = "none";
	bool didCompose = false; // this mod's composition wrote it into the game's picture (MfgOutputsPolicy.h)
	const char* gameReadsDoneReason = "none";
};

struct WindowSummary
{
	uint64_t realFrames = 0u;
	uint64_t evals = 0u;
	uint32_t maxFrameCount = 1u;
	uint32_t outRealIndexMask = 0u; // bit (frameIndex - 1) set when OutputReal != nullptr
	uint64_t laterOutRealCalls = 0u;
	uint64_t outRealSamePtr = 0u;
	uint64_t bbSamePtr = 0u;
	uint64_t bothSamePtr = 0u;
	uint64_t outUavCount = 0u;
	uint64_t outTotalCount = 0u;
	uint32_t lastOutFormat = 0u;
	uint64_t outRealUavCount = 0u;
	uint64_t outRealTotalCount = 0u;
	uint32_t lastOutRealFormat = 0u;
	uint64_t outputRealCopies = 0u;
	uint64_t captureCopies = 0u;
	uint64_t generatedCopies = 0u;
	uint64_t directFirstCount = 0u;
	const char* lastDirectFirstReason = "none";
	uint64_t composedCount = 0u;
	const char* lastGameReadsDoneReason = "none";
	uint64_t outPtrPairs = 0u;
	uint64_t outPtrSameCount = 0u;
	bool verifyEnabled = false;
	uint64_t verifySamples = 0u;
	uint64_t verifySame = 0u;
	uint64_t verifyDiff = 0u;
	uint64_t verifySkipped = 0u;
};

// Compares two 2D readback tile buffers row-by-row, ignoring row-pitch padding bytes.
// Returns true iff every pixel byte in [0..height) x [0..rowBytes) is identical.
inline bool CompareTileRows(const uint8_t* a, const uint8_t* b,
	uint32_t height, uint32_t rowBytes, uint32_t rowPitch) noexcept
{
	if (!a || !b || height == 0u || rowBytes == 0u || rowPitch < rowBytes)
		return false;
	for (uint32_t y = 0u; y < height; ++y)
	{
		const size_t off = static_cast<size_t>(y) * static_cast<size_t>(rowPitch);
		if (std::memcmp(a + off, b + off, rowBytes) != 0)
			return false;
	}
	return true;
}

inline std::string FormatIndexMask(uint32_t mask)
{
	if (mask == 0u)
		return "none";
	std::string out;
	for (uint32_t bit = 0u; bit < 8u; ++bit)
	{
		if ((mask & (1u << bit)) != 0u)
		{
			if (!out.empty())
				out += ',';
			out += std::to_string(bit + 1u);
		}
	}
	return out;
}

inline std::string FormatSummaryJson(const WindowSummary& s, const char* outFmtName, const char* outRealFmtName)
{
	const double denom = (s.realFrames > 0u) ? static_cast<double>(s.realFrames) : 1.0;
	const double outRealPerReal = static_cast<double>(s.outputRealCopies) / denom;
	const double capturePerReal = static_cast<double>(s.captureCopies) / denom;
	const double genPerReal = static_cast<double>(s.generatedCopies) / denom;
	const bool outUav = (s.outTotalCount > 0u) && (s.outUavCount == s.outTotalCount);
	const bool outRealUav = (s.outRealTotalCount > 0u) && (s.outRealUavCount == s.outRealTotalCount);
	const std::string idxStr = FormatIndexMask(s.outRealIndexMask);
	const char* outFmt = (outFmtName && outFmtName[0] != '\0') ? outFmtName : "UNKNOWN";
	const char* realFmt = (outRealFmtName && outRealFmtName[0] != '\0') ? outRealFmtName : "none";

	const char* dfReason = (s.lastDirectFirstReason && s.lastDirectFirstReason[0] != '\0')
		? s.lastDirectFirstReason : "none";
	const char* grdReason = (s.lastGameReadsDoneReason && s.lastGameReadsDoneReason[0] != '\0')
		? s.lastGameReadsDoneReason : "none";
	const bool outPtrStable = (s.outPtrPairs > 0u) && (s.outPtrSameCount == s.outPtrPairs);

	char buf[1024]{};
	int n = std::snprintf(buf, sizeof(buf),
		"mfg_copies {\"real_frames\":%llu,\"evals\":%llu,\"mfg\":%u,"
		"\"out_real_indices\":\"%s\",\"later_out_real\":%llu,"
		"\"out_real_same_ptr\":%llu,\"bb_same_ptr\":%llu,\"both_same_ptr\":%llu,"
		"\"out_uav\":%s,\"out_fmt\":\"%s\",\"out_real_uav\":%s,\"out_real_fmt\":\"%s\","
		"\"copies_per_real\":{\"output_real\":%.2f,\"capture\":%.2f,\"generated\":%.2f},"
		"\"copy_counts\":{\"output_real\":%llu,\"capture\":%llu,\"generated\":%llu},"
		"\"direct_first\":%llu,\"direct_first_reason\":\"%s\",\"composed\":%llu,\"out_ptr_stable\":%s,\"game_reads_done\":\"%s\",",
		static_cast<unsigned long long>(s.realFrames),
		static_cast<unsigned long long>(s.evals),
		s.maxFrameCount + 1u,
		idxStr.c_str(),
		static_cast<unsigned long long>(s.laterOutRealCalls),
		static_cast<unsigned long long>(s.outRealSamePtr),
		static_cast<unsigned long long>(s.bbSamePtr),
		static_cast<unsigned long long>(s.bothSamePtr),
		outUav ? "true" : "false",
		outFmt,
		outRealUav ? "true" : "false",
		realFmt,
		outRealPerReal,
		capturePerReal,
		genPerReal,
		static_cast<unsigned long long>(s.outputRealCopies),
		static_cast<unsigned long long>(s.captureCopies),
		static_cast<unsigned long long>(s.generatedCopies),
		static_cast<unsigned long long>(s.directFirstCount),
		dfReason,
		static_cast<unsigned long long>(s.composedCount),
		outPtrStable ? "true" : "false",
		grdReason);

	std::string res = (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
	if (!s.verifyEnabled)
	{
		res += "\"verify\":\"off\"}";
	}
	else
	{
		char vbuf[160]{};
		int vn = std::snprintf(vbuf, sizeof(vbuf),
			"\"verify\":{\"samples\":%llu,\"same\":%llu,\"diff\":%llu,\"skipped\":%llu}}",
			static_cast<unsigned long long>(s.verifySamples),
			static_cast<unsigned long long>(s.verifySame),
			static_cast<unsigned long long>(s.verifyDiff),
			static_cast<unsigned long long>(s.verifySkipped));
		if (vn > 0)
			res.append(vbuf, static_cast<size_t>(vn));
	}
	return res;
}

class MfgCopiesTracker
{
public:
	void SetVerifyEnabled(bool enabled) noexcept { verifyEnabled_ = enabled; }
	bool VerifyEnabled() const noexcept { return verifyEnabled_; }

	void Reset() noexcept
	{
		window_ = {};
		window_.verifyEnabled = verifyEnabled_;
		windowStartMs_ = 0u;
		pairHadOutputReal_ = false;
		pairOutputRealPtr_ = 0u;
		pairBackbufferPtr_ = 0u;
		pairOutputPtr_ = 0u;
	}

	void RecordVerifyResult(bool identical) noexcept
	{
		++window_.verifySamples;
		if (identical)
			++window_.verifySame;
		else
			++window_.verifyDiff;
	}

	void RecordVerifySkipped() noexcept
	{
		++window_.verifySkipped;
	}

	bool PairOutputRealMatches(uintptr_t outputRealPtr, uintptr_t backbufferPtr) const noexcept
	{
		return pairHadOutputReal_ && outputRealPtr != 0u &&
			outputRealPtr == pairOutputRealPtr_ && backbufferPtr == pairBackbufferPtr_;
	}

	// Records one Evaluate() call. Returns true and fills outSummary when a >= 10s window completes.
	bool RecordEval(const EvalSample& sample, uint64_t nowMs, WindowSummary& outSummary) noexcept
	{
		if (windowStartMs_ == 0u)
		{
			windowStartMs_ = nowMs;
			window_.verifyEnabled = verifyEnabled_;
		}

		++window_.evals;
		if (sample.gameReadsDoneReason && sample.gameReadsDoneReason[0] != '\0')
			window_.lastGameReadsDoneReason = sample.gameReadsDoneReason;
		if (sample.frameCount > window_.maxFrameCount)
			window_.maxFrameCount = sample.frameCount;

		if (sample.frameIndex == 1u)
		{
			++window_.realFrames;
			pairHadOutputReal_ = sample.hasOutputReal;
			pairOutputRealPtr_ = sample.outputRealPtr;
			pairBackbufferPtr_ = sample.backbufferPtr;
			pairOutputPtr_ = sample.outputPtr;
			if (sample.didDirectFirst)
				++window_.directFirstCount;
			if (sample.directFirstReason && sample.directFirstReason[0] != '\0')
				window_.lastDirectFirstReason = sample.directFirstReason;
		}
		else
		{
			if (sample.frameIndex == 2u && pairOutputPtr_ != 0u && sample.outputPtr != 0u)
			{
				++window_.outPtrPairs;
				if (sample.outputPtr == pairOutputPtr_)
					++window_.outPtrSameCount;
			}
			if (sample.hasOutputReal)
		{
			++window_.laterOutRealCalls;
			const bool sameOutReal = pairHadOutputReal_ && (sample.outputRealPtr == pairOutputRealPtr_);
			const bool sameBb = (sample.backbufferPtr != 0u) && (sample.backbufferPtr == pairBackbufferPtr_);
			if (sameOutReal)
				++window_.outRealSamePtr;
			if (sameBb)
				++window_.bbSamePtr;
			if (sameOutReal && sameBb)
				++window_.bothSamePtr;
			}
		}

		if (sample.hasOutputReal)
		{
			if (sample.frameIndex >= 1u && sample.frameIndex <= 8u)
				window_.outRealIndexMask |= (1u << (sample.frameIndex - 1u));
			++window_.outRealTotalCount;
			if (sample.outputRealHasUav)
				++window_.outRealUavCount;
			window_.lastOutRealFormat = sample.outputRealFormat;
		}

		if (sample.hasOutput)
		{
			++window_.outTotalCount;
			if (sample.outputHasUav)
				++window_.outUavCount;
			window_.lastOutFormat = sample.outputFormat;
		}

		if (sample.didOutputRealCopy)
			++window_.outputRealCopies;
		if (sample.didCaptureCopy)
			++window_.captureCopies;
		if (sample.didGeneratedCopy)
			++window_.generatedCopies;
		if (sample.didCompose)
			++window_.composedCount;

		if (nowMs >= windowStartMs_ && (nowMs - windowStartMs_) >= kLogIntervalMs && window_.realFrames > 0u)
		{
			outSummary = window_;
			outSummary.verifyEnabled = verifyEnabled_;
			window_ = {};
			window_.verifyEnabled = verifyEnabled_;
			windowStartMs_ = nowMs;
			return true;
		}
		return false;
	}

private:
	WindowSummary window_{};
	uint64_t windowStartMs_ = 0u;
	bool verifyEnabled_ = false;
	bool pairHadOutputReal_ = false;
	uintptr_t pairOutputRealPtr_ = 0u;
	uintptr_t pairBackbufferPtr_ = 0u;
	uintptr_t pairOutputPtr_ = 0u;
};

} // namespace xefg_mfg_copies
