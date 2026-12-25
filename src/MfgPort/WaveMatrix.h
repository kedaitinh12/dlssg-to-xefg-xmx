#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Minimal WaveMatrix probe and per-device self-test cache for Model 18 NetworkPort (v17r101, B5).
// Supports 3 backends: None / DotProduct / LinAlg (RDNA 3/4 matrix backends intentionally excluded).
//
// Reuses xefg_dp4a_port::CheckDotProducts, d3d12_native_wmma::ProbeLinAlgCaps, and
// d3d12_native_wmma::RunLinAlgWmmaSelfTest lazily (at most once per ID3D12Device*) and shares
// self-test results bidirectionally with wmma_route so no duplicate GPU self-test ever runs.

#include "NetworkPortPolicy.h"

#include <cstdint>
#include <filesystem>
#include <string>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <d3d12.h>
#endif

namespace xefg_wave_matrix
{

using LogFn = void (*)(const char* stage, const std::string& fields) noexcept;

struct ProbeResult
{
	xefg_dp4a_perf::DotSupportDecision dot{};
	bool sm610 = false;
	bool hasLinAlgPrereqs = false;
	bool shape16x16x16 = false;
	bool shape16x32x8 = false;
	bool selfTestK16Ran = false;
	bool selfTestK16Passed = false;
	bool selfTestK32Ran = false;
	bool selfTestK32Passed = false;
	xefg_network_port::LinAlgShapePref shapePref = xefg_network_port::LinAlgShapePref::Auto;
	bool shapePrefInvalid = false;
	bool linAlgRtx50 = false;
	const char* linAlgProfileReason = "default_rtx30";
};

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
void SetLog(LogFn fn) noexcept;

// Lazy per-device cached probe. Safe to call even when Model 16 WMMA route never ran.
ProbeResult Probe(ID3D12Device* device, uint32_t vendorId, const std::filesystem::path& programsDir) noexcept;

// Records a LinAlg GPU self-test result produced by another route (e.g. Model 16 wmma_route)
// for `device` so WaveMatrix::Probe reuses it without running a second GPU self-test.
void RecordExternalLinAlgSelfTest(ID3D12Device* device, bool isK32, bool passed) noexcept;

// Returns true and populates `outPassed` if a LinAlg self-test for `device` and shape (`isK32`)
// has already been cached (either by WaveMatrix::Probe or by RecordExternalLinAlgSelfTest).
bool TryGetCachedLinAlgSelfTest(ID3D12Device* device, bool isK32, bool& outPassed) noexcept;

// Drops cached probe/self-test state for `device` when the last context on that device is destroyed.
void Release(ID3D12Device* device) noexcept;

#endif

} // namespace xefg_wave_matrix
