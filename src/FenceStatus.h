#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Cross-platform D3D12 fence completion classifier distinguishing normal completion
// from DEVICE_REMOVED (ID3D12Fence::GetCompletedValue() == UINT64_MAX).

#include <cstdint>

namespace xefg_fence
{

enum class FenceState : uint8_t
{
	Pending = 0,
	Completed = 1,
	DeviceRemoved = 2,
};

// Classifies a D3D12 fence's GetCompletedValue() against a target value.
// ID3D12Fence::GetCompletedValue() returns UINT64_MAX when the device has been removed (TDR),
// which must never be confused with normal GPU completion.
inline constexpr FenceState ClassifyFenceDone(uint64_t completedValue, uint64_t targetValue) noexcept
{
	if (completedValue == UINT64_MAX)
		return FenceState::DeviceRemoved;
	return (completedValue >= targetValue) ? FenceState::Completed : FenceState::Pending;
}

// True only when the GPU genuinely reached targetValue (false on Pending or DeviceRemoved).
inline constexpr bool IsFenceCompleted(uint64_t completedValue, uint64_t targetValue) noexcept
{
	return ClassifyFenceDone(completedValue, targetValue) == FenceState::Completed;
}

// True when a deferred resource or ring slot can safely be retired (either Completed or DeviceRemoved).
inline constexpr bool IsFenceSafeToRetire(uint64_t completedValue, uint64_t targetValue) noexcept
{
	const auto st = ClassifyFenceDone(completedValue, targetValue);
	return st == FenceState::Completed || st == FenceState::DeviceRemoved;
}

inline constexpr const char* FenceStateName(FenceState st) noexcept
{
	switch (st)
	{
	case FenceState::Pending:       return "pending";
	case FenceState::Completed:     return "completed";
	case FenceState::DeviceRemoved: return "device_removed";
	default:                        return "unknown";
	}
}

} // namespace xefg_fence
