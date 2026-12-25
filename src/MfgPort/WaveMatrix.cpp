// SPDX-License-Identifier: GPL-3.0-or-later
//
// Minimal WaveMatrix probe and per-device self-test cache for Model 18 NetworkPort (v17r101, B5).

#include "WaveMatrix.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)

#include "AdapterArch.h"
#include "AdapterIdentity.h"
#include "Dp4aNetworkPort.h"
#include "Wmma/d3d12_native_wmma.h"

#include <Windows.h>
#include <atomic>
#include <cwchar>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace xefg_wave_matrix
{

namespace
{

std::atomic<LogFn> gLogFn{ nullptr };

void EmitLog(const char* stage, const std::string& fields) noexcept
{
	if (const LogFn fn = gLogFn.load(std::memory_order_acquire))
		fn(stage, fields);
}

struct DeviceCacheEntry
{
	bool probed = false;
	bool hasK16 = false;
	bool k16Passed = false;
	bool hasK32 = false;
	bool k32Passed = false;
	ProbeResult result{};
};

std::mutex gCacheMutex;
std::unordered_map<uint64_t, DeviceCacheEntry> gCache;
std::unordered_map<ID3D12Device*, uint64_t> gDeviceToLuid;

uint64_t DeviceLuidKey(ID3D12Device* device) noexcept
{
	if (!device)
		return 0u;
	const LUID luid = device->GetAdapterLuid();
	return (static_cast<uint64_t>(static_cast<uint32_t>(luid.HighPart)) << 32) |
	       static_cast<uint64_t>(luid.LowPart);
}

VulkanPolicy::NvidiaLinAlgProfileOverride ReadNvidiaLinAlgProfileOverride() noexcept
{
	wchar_t env[32]{};
	const DWORD len = GetEnvironmentVariableW(L"XEFG_NVIDIA_LINALG_PROFILE", env, 32);
	if (len >= 32)
		return VulkanPolicy::NvidiaLinAlgProfileOverride::Auto;
	if (len > 0 && (_wcsicmp(env, L"rtx30") == 0 || _wcsicmp(env, L"30") == 0))
		return VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx30;
	if (len > 0 && (_wcsicmp(env, L"rtx50") == 0 || _wcsicmp(env, L"50") == 0))
		return VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx50;
	if (len == 0)
	{
		// Upstream alias when XEFG_NVIDIA_LINALG_PROFILE is unset: DLSSG_TO_XEFG_LINALG_TUNING=rtx50 picks the RTX 50
		// tile configs, any other non-empty value the RTX 30 ones (WaveMatrix.cpp's strcmp)
		wchar_t up[32]{};
		const DWORD upLen = GetEnvironmentVariableW(L"DLSSG_TO_XEFG_LINALG_TUNING", up, 32);
		if (upLen > 0)
			return (upLen < 32 && std::wcscmp(up, L"rtx50") == 0) ? VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx50
			                                                       : VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx30;
	}
	return VulkanPolicy::NvidiaLinAlgProfileOverride::Auto;
}

bool ReadEnvAscii(const wchar_t* name, std::string& out) noexcept
{
	wchar_t buf[128]{};
	const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
	if (len == 0 || len >= std::size(buf))
		return false;
	out.clear();
	out.reserve(len);
	for (DWORD i = 0; i < len; ++i)
		out.push_back(buf[i] < 0x80 ? static_cast<char>(buf[i]) : '?');
	return true;
}

bool IsEnvOn(const wchar_t* name) noexcept
{
	wchar_t buf[16]{};
	const DWORD len = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
	if (len == 0 || len >= std::size(buf))
		return false;
	return buf[0] == L'1' || _wcsicmp(buf, L"true") == 0 || _wcsicmp(buf, L"on") == 0 || _wcsicmp(buf, L"yes") == 0;
}

#if defined(_WIN32)
std::vector<uint8_t> LoadShaderBlob(const std::filesystem::path& path) noexcept
{
	std::vector<uint8_t> out;
	try
	{
		std::ifstream f(path, std::ios::binary | std::ios::ate);
		if (!f.is_open())
			return out;
		const auto sz = f.tellg();
		if (sz <= 0 || sz > (16 * 1024 * 1024))
			return out;
		out.resize(static_cast<size_t>(sz));
		f.seekg(0, std::ios::beg);
		if (!f.read(reinterpret_cast<char*>(out.data()), sz))
			out.clear();
	}
	catch (...)
	{
		out.clear();
	}
	return out;
}

bool RunAndLogSelfTest(
	ID3D12Device* device,
	const std::filesystem::path& primaryPath,
	const std::filesystem::path& fallbackPath,
	const char* shapeLabel) noexcept
{
	auto blob = LoadShaderBlob(primaryPath);
	if (blob.empty() && !fallbackPath.empty())
		blob = LoadShaderBlob(fallbackPath);
	if (blob.empty())
	{
		EmitLog("wave_matrix_selftest",
			std::string("\"status\":\"missing\",\"shape\":\"") + shapeLabel + "\"");
		return false;
	}
	const auto stRes = xefg_wmma::RunLinAlgWmmaSelfTest(device, blob.data(), blob.size(), 2000u);
	char msBuf[32]{};
	std::snprintf(msBuf, sizeof(msBuf), "%.1f", stRes.elapsedMs);
	EmitLog("wave_matrix_selftest",
		std::string("\"status\":\"") + (stRes.passed ? "verified" : "rejected") +
		"\",\"shape\":\"" + shapeLabel +
		"\",\"matches\":" + std::to_string(stRes.matches) +
		",\"elapsed_ms\":" + msBuf +
		",\"hr\":\"" + adapter_identity::Hex32(static_cast<uint32_t>(stRes.hr)) +
		"\",\"timed_out\":" + (stRes.timedOut ? "true" : "false") +
		",\"device_removed\":" + (stRes.deviceRemoved ? "true" : "false") +
		",\"stage\":\"" + stRes.failStage + "\"");
	return stRes.passed;
}
#endif

} // namespace

void SetLog(LogFn fn) noexcept
{
	gLogFn.store(fn, std::memory_order_release);
}

void RecordExternalLinAlgSelfTest(ID3D12Device* device, bool isK32, bool passed) noexcept
{
	if (!device)
		return;
	std::lock_guard lock(gCacheMutex);
	const uint64_t key = DeviceLuidKey(device);
	gDeviceToLuid[device] = key;
	auto& entry = gCache[key];
	if (isK32)
	{
		entry.hasK32 = true;
		entry.k32Passed = passed;
		entry.result.selfTestK32Ran = true;
		entry.result.selfTestK32Passed = passed;
	}
	else
	{
		entry.hasK16 = true;
		entry.k16Passed = passed;
		entry.result.selfTestK16Ran = true;
		entry.result.selfTestK16Passed = passed;
	}
}

bool TryGetCachedLinAlgSelfTest(ID3D12Device* device, bool isK32, bool& outPassed) noexcept
{
	if (!device)
		return false;
	std::lock_guard lock(gCacheMutex);
	const uint64_t key = DeviceLuidKey(device);
	gDeviceToLuid[device] = key;
	const auto it = gCache.find(key);
	if (it == gCache.end())
		return false;
	if (isK32 && it->second.hasK32)
	{
		outPassed = it->second.k32Passed;
		return true;
	}
	if (!isK32 && it->second.hasK16)
	{
		outPassed = it->second.k16Passed;
		return true;
	}
	return false;
}

ProbeResult Probe(ID3D12Device* device, uint32_t vendorId, const std::filesystem::path& programsDir) noexcept
{
	ProbeResult res{};
	if (!device)
		return res;

	bool hasK16 = false;
	bool k16Passed = false;
	bool hasK32 = false;
	bool k32Passed = false;
	{
		std::lock_guard lock(gCacheMutex);
		const uint64_t key = DeviceLuidKey(device);
		gDeviceToLuid[device] = key;
		const auto it = gCache.find(key);
		if (it != gCache.end())
		{
			if (it->second.probed)
				return it->second.result;
			hasK16 = it->second.hasK16;
			k16Passed = it->second.k16Passed;
			hasK32 = it->second.hasK32;
			k32Passed = it->second.k32Passed;
		}
	}

	// Read XEFG_LINALG_SHAPE / DLSSG_TO_XEFG_LINALG_SHAPE (XEFG_* wins; invalid primary blocks alias).
	std::string primaryShapeRaw;
	std::string aliasShapeRaw;
	const std::optional<std::string_view> primaryShapeOpt =
		ReadEnvAscii(L"XEFG_LINALG_SHAPE", primaryShapeRaw) ? std::optional<std::string_view>(primaryShapeRaw) : std::nullopt;
	const std::optional<std::string_view> aliasShapeOpt =
		ReadEnvAscii(L"DLSSG_TO_XEFG_LINALG_SHAPE", aliasShapeRaw) ? std::optional<std::string_view>(aliasShapeRaw) : std::nullopt;
	const auto shapeRes = xefg_network_port::ResolveAliasedLinAlgShapeEnv(primaryShapeOpt, aliasShapeOpt);
	res.shapePref = shapeRes.value;
	res.shapePrefInvalid = shapeRes.invalid;

	// Reuse existing DotProduct capability check (self-classifies vendor/arch via AdapterArch).
	res.dot = xefg_dp4a_port::CheckDotProducts(device, vendorId);
	const auto archInfo = adapter_arch::ClassifyAdapterInfo(device->GetAdapterLuid());
	const uint32_t effectiveVendorId = (archInfo.vendorId != 0u) ? archInfo.vendorId : vendorId;
	const uint32_t effectiveDeviceId = (archInfo.deviceId != 0u) ? archInfo.deviceId : res.dot.deviceId;
	const auto profDec = VulkanPolicy::SelectNvidiaLinAlgProfile(effectiveDeviceId, ReadNvidiaLinAlgProfileOverride());
	res.linAlgRtx50 = (profDec.profile == VulkanPolicy::NvidiaLinAlgProfile::Rtx50);
	res.linAlgProfileReason = profDec.reason;

	// Reuse existing SM 6.10 Linear Algebra capability probe.
	const bool amdLinAlgUnlock = IsEnvOn(L"AMD_LINALG_UNLOCK");
	const auto linAlgCaps = xefg_wmma::ProbeLinAlgCaps(device, effectiveVendorId, amdLinAlgUnlock);
	res.sm610 = linAlgCaps.sm610;
	res.hasLinAlgPrereqs = linAlgCaps.HasBasePrerequisites();
	res.shape16x16x16 = linAlgCaps.shape16x16x16.Usable();
	res.shape16x32x8 = linAlgCaps.shape16x32x8.Usable();

	// Reuse cached external self-test results if Model 16 WMMA route already ran on this device.
	if (hasK32)
	{
		res.selfTestK32Ran = true;
		res.selfTestK32Passed = k32Passed;
	}
	if (hasK16)
	{
		res.selfTestK16Ran = true;
		res.selfTestK16Passed = k16Passed;
	}

	// Lazily run self-tests at most once per device when SM 6.10 LinAlg prerequisites are met
	// and the shape was not already verified by wmma_route.
#if defined(_WIN32)
	if (res.hasLinAlgPrereqs && !programsDir.empty())
	{
		const auto wmmaDir = programsDir / L"wmma";
		if (res.shape16x32x8 && !res.selfTestK32Ran)
		{
			res.selfTestK32Ran = true;
			res.selfTestK32Passed = RunAndLogSelfTest(
				device,
				wmmaDir / L"linalg_k32" / L"xefg_linalg_selftest.dxil",
				{},
				"16x32x8");
		}
		if (res.shape16x16x16 && !res.selfTestK16Ran)
		{
			res.selfTestK16Ran = true;
			res.selfTestK16Passed = RunAndLogSelfTest(
				device,
				wmmaDir / L"linalg" / L"xefg_linalg_selftest.dxil",
				wmmaDir / L"linalg" / L"xefg_linalg_selftest.dxbc",
				"16x16x16");
		}
	}
#else
	(void)programsDir;
#endif

	{
		std::lock_guard lock(gCacheMutex);
		const uint64_t key = DeviceLuidKey(device);
		gDeviceToLuid[device] = key;
		auto& entry = gCache[key];
		// Preserve any external self-test recorded while we were probing without holding the lock.
		if (entry.hasK32 && !res.selfTestK32Ran)
		{
			res.selfTestK32Ran = true;
			res.selfTestK32Passed = entry.k32Passed;
		}
		if (entry.hasK16 && !res.selfTestK16Ran)
		{
			res.selfTestK16Ran = true;
			res.selfTestK16Passed = entry.k16Passed;
		}
		if (res.selfTestK32Ran)
		{
			entry.hasK32 = true;
			entry.k32Passed = res.selfTestK32Passed;
		}
		if (res.selfTestK16Ran)
		{
			entry.hasK16 = true;
			entry.k16Passed = res.selfTestK16Passed;
		}
		entry.result = res;
		entry.probed = true;
		return entry.result;
	}
}

void Release(ID3D12Device* device) noexcept
{
	if (!device)
		return;
	// Never dereference `device` here: callers (e.g. host mode) may call Release after context teardown.
	std::lock_guard lock(gCacheMutex);
	const auto mapIt = gDeviceToLuid.find(device);
	if (mapIt == gDeviceToLuid.end())
		return;
	const uint64_t luid = mapIt->second;
	gDeviceToLuid.erase(mapIt);
	for (const auto& kv : gDeviceToLuid)
	{
		if (kv.second == luid)
			return;
	}
	gCache.erase(luid);
}

} // namespace xefg_wave_matrix

#endif
