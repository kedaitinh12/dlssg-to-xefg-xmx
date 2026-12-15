#pragma once

// Pure cross-platform policy for rendering the top Status line in the XeMFG XMX tab
// when the DLSSG wrapper is idle (e.g. OptiScaler FGOutput = XeFG host mode).
// Kept free of Windows/D3D12 headers so unit tests run directly on Linux.

#include <cstdint>
#include <string>
#include <string_view>

namespace PluginStatusPolicy
{
	enum class HostStatusKind
	{
		None,
		Active,
		Ready,
		Poisoned,
	};

	struct HostStatusInput
	{
		bool hostActive = false;
		bool hostPoisoned = false;
		std::string_view route;
		int32_t model = 0;
		uint32_t fgFactor = 0; // 0 = unknown
		bool executing = false;
	};

	struct HostStatusDisplay
	{
		HostStatusKind kind = HostStatusKind::None;
		std::string text;
	};

	inline HostStatusDisplay EvaluateHostStatus(const HostStatusInput& in)
	{
		if (in.hostPoisoned)
			return { HostStatusKind::Poisoned, "XeFG output mode: poisoned (restart game)" };

		if (in.hostActive && in.executing)
		{
			std::string detail = !in.route.empty()
				? std::string(in.route)
				: ("model " + std::to_string(in.model));
			if (in.fgFactor >= 2u)
			{
				detail += ", ";
				detail += std::to_string(in.fgFactor);
				detail += 'x';
			}
			return { HostStatusKind::Active, "XeFG output mode: active (" + detail + ")" };
		}

		if (in.hostActive)
			return { HostStatusKind::Ready, "XeFG output mode: ready (FG off)" };

		return { HostStatusKind::None, {} };
	}
} // namespace PluginStatusPolicy
