// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// What the feed reads of the calls a game makes to its own DLSS, declared from scratch: NVIDIA's headers aren't GPL compatible
// (src/NGX.h). Names and values are the interface.
#include "../../../NGX.h"

struct NVSDK_NGX_Parameter : NGXParameter
{
};

#define NVSDK_NGX_SUCCEED(r) ((r) == NGX_SUCCESS)
#define NVSDK_NGX_FAILED(r) (((r) & 0xFFF00000u) == NGX_FAIL)

enum : int
{
	NVSDK_NGX_DLSS_Feature_Flags_IsHDR = 1 << 0,
	NVSDK_NGX_DLSS_Feature_Flags_MVLowRes = 1 << 1,
	NVSDK_NGX_DLSS_Feature_Flags_MVJittered = 1 << 2,
	NVSDK_NGX_DLSS_Feature_Flags_DepthInverted = 1 << 3,
	NVSDK_NGX_DLSS_Feature_Flags_AutoExposure = 1 << 6,
};
