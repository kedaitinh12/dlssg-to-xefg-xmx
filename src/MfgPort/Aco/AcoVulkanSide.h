#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a Vulkan game's chain of ACO's kernels (src/vulkan/AcoVulkan.h) and the option have to say to each other. wmma_route.cpp has the option for both sides

#include "AcoCompose.h" // Mode, Status

#include <atomic>

namespace xefg_aco
{

struct VulkanSide
{
	std::atomic<Mode> wanted{ Mode::Off };
	std::atomic<bool> again{ false };  // turned on by hand, after a refusal
	std::atomic<bool> byHand{ false }; // and so after a crash, too
	std::atomic<bool> here{ false };   // a game's device runs XeFG by Vulkan
	std::atomic<const char*> why{ nullptr }; // the chain isn't there: a reason of xefg_aco::vk, or null
	std::atomic<Status> status{};

	Status Is() const noexcept
	{
		const Status s = status.load(std::memory_order_acquire);
		return wanted.load(std::memory_order_acquire) == Mode::Off ? Status{} : s.stage == Stage::Off ? Status{ Stage::Waiting } : s;
	}
};
inline VulkanSide& TheVulkan() noexcept
{
	static VulkanSide side;
	return side;
}

} // namespace xefg_aco
