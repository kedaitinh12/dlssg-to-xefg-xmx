// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "NGX.h"

#include <array>
#include <cstddef>
#include <cstdint>

// DLSSG.OutputDisableInterpolation. By NVIDIA's header (nvsdk_ngx_defs_dlssg.h) it is a buffer of the caller's, of 4 bytes or more, and DLSS-G writes a 1
// into it where the frame that it was to generate is not to be shown. Here that is each frame that is only the real one again: a first frame, one after a
// cut, one that XeFG didn't make. Streamline shows none of them then. That a frame which could not be generated says so there, next to the real frame in
// the picture for callers that don't read it, is after d4r's DLSS-G host (fg/dlssg/host/dlssg_host.cpp, showRealFrame, Copyright 2026 itchyfeetleech,
// project dlssg-amd, and the d4r contributors, GPL-3.0-only).
namespace skip_hint
{
	inline constexpr const char* kName = "DLSSG.OutputDisableInterpolation";

	// What the caller put there. Until now the mod took it for a number, which some callers may still mean: a number is no address
	template <class Resource> struct Given
	{
		Resource* buffer = nullptr;
		bool off = false; // a number, and not 0: nothing is to be generated
	};
	template <class Resource> Given<Resource> Of(const NGXParameter& parameters)
	{
		constexpr uintptr_t kNoAddress = 0x10000u;
		auto* const at = parameters.GetOr<Resource*>(kName, nullptr);
		if (reinterpret_cast<uintptr_t>(at) >= kNoAddress)
			return { at, false };
		return { nullptr, at != nullptr || parameters.GetOr<uint32_t>(kName, 0u) != 0u };
	}

	// Which buffers may still say "don't show": only those need a 0 again. A caller whose frames are all good gets nothing written at all
	class Marked
	{
	public:
		// Whether this has to be written for this frame
		bool Needs(const void* buffer, bool skip) noexcept
		{
			if (!buffer)
				return false;
			const void** free = nullptr;
			for (const void*& b : buffers_)
			{
				if (b == buffer)
				{
					if (!skip)
						b = nullptr;
					return true;
				}
				if (!b && !free)
					free = &b;
			}
			if (!skip)
				return false;
			(free ? *free : buffers_[next_++ % buffers_.size()]) = buffer;
			return true;
		}

	private:
		std::array<const void*, 32> buffers_{}; // more than one for each frame that is on its way
		size_t next_ = 0u;
	};
}
