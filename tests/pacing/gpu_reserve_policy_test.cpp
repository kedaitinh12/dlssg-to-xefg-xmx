#include "pacing/GpuReservePolicy.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

using Pacing::ComputeSpikeShare;
using Pacing::GpuReserveGovernor;
using Pacing::GpuReserveInput;

namespace
{
void TestComputeSpikeShare()
{
	std::vector<float> smooth(60, 16.6f);
	assert(ComputeSpikeShare(smooth.data(), smooth.size()) == 0.0f);

	// 3 spikes out of 60 = 5% (> 1.5 * 16.6 = 24.9 and > 20.6)
	std::vector<float> spiky = smooth;
	spiky[5] = 30.0f;
	spiky[25] = 35.0f;
	spiky[45] = 28.0f;
	const float share = ComputeSpikeShare(spiky.data(), spiky.size());
	assert(std::fabs(share - 0.05f) < 1e-5f);

	// Too few samples -> 0
	std::vector<float> few(9, 16.6f);
	few[0] = 50.0f;
	assert(ComputeSpikeShare(few.data(), few.size()) == 0.0f);

	// Non-finite samples ignored cleanly
	std::vector<float> mixed = smooth;
	mixed[0] = std::numeric_limits<float>::quiet_NaN();
	mixed[1] = -1.0f;
	assert(ComputeSpikeShare(mixed.data(), mixed.size()) == 0.0f);
}

void TestSmoothFullLoadDoesNotCap()
{
	GpuReserveGovernor gov;
	GpuReserveInput in{};
	in.generating = true;
	in.multiplier = 2u;
	in.loadPct = 99.0f;
	in.spikeShare = 0.0f;
	in.outFps = 120.0f;

	for (int t = 1; t <= 20; ++t)
	{
		in.seconds = static_cast<double>(t);
		assert(!gov.Update(in));
		assert(gov.Cap() == 0u);
	}
}

void TestStarvationStepDownBackoffAndRecovery()
{
	GpuReserveGovernor gov;
	GpuReserveInput in{};
	in.generating = true;
	in.multiplier = 2u;
	in.loadPct = 98.0f;
	in.spikeShare = 0.06f;
	in.outFps = 120.0f;

	// First 5 seconds are settle window (t=1..5)
	for (int t = 1; t <= 5; ++t)
	{
		in.seconds = static_cast<double>(t);
		(void)gov.Update(in);
		assert(gov.Cap() == 0u);
	}

	// Next 3 seconds (t=6..8) trigger first -5% step down: floor(120 * 0.95) = 114
	bool changed = false;
	for (int t = 6; t <= 9; ++t)
	{
		in.seconds = static_cast<double>(t);
		changed = gov.Update(in) || changed;
	}
	assert(changed);
	assert(gov.Cap() == 114u);
	assert(gov.InForce(0u) == 114u);
	assert(gov.InForce(100u) == 100u);

	// Clean frames with clear GPU room (< 90% load) recover faster (0.4 * 10s = 4s)
	in.loadPct = 80.0f;
	in.spikeShare = 0.0f;
	in.outFps = 114.0f;
	uint32_t beforeUp = gov.Cap();
	for (int t = 10; t <= 14; ++t)
	{
		in.seconds = static_cast<double>(t);
		(void)gov.Update(in);
	}
	assert(gov.Cap() > beforeUp);

	// Stutter returns right after a step up -> upWait doubles (10s -> 20s)
	in.loadPct = 98.0f;
	in.spikeShare = 0.08f;
	in.outFps = static_cast<float>(gov.Cap());
	for (int t = 15; t <= 18; ++t)
	{
		in.seconds = static_cast<double>(t);
		(void)gov.Update(in);
	}
	assert(gov.UpWaitSeconds() >= 20.0 - 1e-6);

	// Single-tick generation gap must NOT clear cap
	const uint32_t capBeforeGap = gov.Cap();
	in.generating = false;
	in.seconds = 19.0;
	(void)gov.Update(in);
	assert(gov.Cap() == capBeforeGap);

	// Second consecutive non-generating tick clears cap
	in.seconds = 20.0;
	(void)gov.Update(in);
	assert(gov.Cap() == 0u);
}

void TestMultiplierChangeClearsCapAndRespectsFloor()
{
	GpuReserveGovernor gov;
	GpuReserveInput in{};
	in.generating = true;
	in.multiplier = 3u;
	in.loadPct = 99.0f;
	in.spikeShare = 0.10f;
	in.outFps = 92.0f; // near floor 30*3 = 90

	for (int t = 1; t <= 12; ++t)
	{
		in.seconds = static_cast<double>(t);
		(void)gov.Update(in);
	}
	assert(gov.Cap() == 90u);
	assert(gov.AtFloor());

	// Switching multiplier to 4x must clear the 3x cap immediately
	in.multiplier = 4u;
	in.seconds = 13.0;
	assert(gov.Update(in));
	assert(gov.Cap() == 0u);
}
} // namespace

int main()
{
	TestComputeSpikeShare();
	TestSmoothFullLoadDoesNotCap();
	TestStarvationStepDownBackoffAndRecovery();
	TestMultiplierChangeClearsCapAndRespectsFloor();
	std::puts("gpu_reserve_policy_test: PASS (4/4)");
	return 0;
}
