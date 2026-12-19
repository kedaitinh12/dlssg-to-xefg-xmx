#pragma once

// Frame Warp D0 (v17r104) runtime entry points (log-only, opt-in via XEFG_WARP_PROBE=1).
// When XEFG_WARP_PROBE is unset or 0, no hooks are installed and all calls return immediately.

#include <cstdint>

namespace warp_probe
{

// Cached check of XEFG_WARP_PROBE env var. Zero overhead when off.
bool IsEnabled() noexcept;

// Consumes accumulated relative mouse deltas, feeds viewMatrix into AxisCalibrator + LagEstimator,
// and emits a `warp_probe {...}` log line every 5 seconds.
void ObserveFrame(const float* viewMatrix, bool resetHistory, uint64_t nowTickMs) noexcept;

// Soft-resets view tracking and caps trust <= 5 (e.g., on FG pause/reset or camera cut), preserving sensitivity.
void NotifyReset() noexcept;

// Hard-resets calibrator, learned sensitivity, and lag history (e.g., on device/swapchain teardown).
void NotifyHardReset() noexcept;

} // namespace warp_probe
