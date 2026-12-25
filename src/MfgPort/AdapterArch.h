#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Shared physical adapter architecture classifier (v17r100).
// Probes true hardware PCI IDs via adapter_identity::Probe(LUID) (DXCore/D3DKMT, resilient to DXGI spoofing)
// and classifies AMD architecture via VulkanPolicy::ClassifyAmdArch, cached by last LUID.

#include "AdapterIdentity.h"
#include "../vulkan/VulkanPolicy.h"

#include <cstdint>
#include <mutex>

namespace adapter_arch
{
struct AdapterClassification
{
	uint32_t vendorId = 0u;
	uint32_t deviceId = 0u;
	VulkanPolicy::AmdArch arch = VulkanPolicy::AmdArch::Unknown;
};

inline AdapterClassification ClassifyAdapterInfo(LUID luid) noexcept
{
	static std::mutex sMutex;
	static bool sValid = false;
	static LUID sLastLuid{};
	static AdapterClassification sLastResult{};
	{
		std::lock_guard lock(sMutex);
		if (sValid && sLastLuid.LowPart == luid.LowPart && sLastLuid.HighPart == luid.HighPart)
			return sLastResult;
	}

	const auto probe = adapter_identity::Probe(luid);
	AdapterClassification res{};
	res.vendorId = probe.vendorId;
	res.deviceId = probe.deviceId;
	res.arch = VulkanPolicy::ClassifyAmdArch(probe.vendorId, probe.deviceId, probe.description);

	{
		std::lock_guard lock(sMutex);
		sLastLuid = luid;
		sLastResult = res;
		sValid = true;
	}
	return res;
}

inline VulkanPolicy::AmdArch ClassifyAdapter(LUID luid) noexcept
{
	return ClassifyAdapterInfo(luid).arch;
}

inline constexpr const char* AmdArchLogName(VulkanPolicy::AmdArch arch) noexcept
{
	switch (arch)
	{
	case VulkanPolicy::AmdArch::Rdna2: return "rdna2";
	case VulkanPolicy::AmdArch::Rdna3: return "rdna3";
	case VulkanPolicy::AmdArch::Rdna4: return "rdna4";
	case VulkanPolicy::AmdArch::Unknown:
	default:                           return "other";
	}
}
} // namespace adapter_arch
