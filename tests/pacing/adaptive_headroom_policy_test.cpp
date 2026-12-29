#include "pacing/AdaptiveHeadroomPolicy.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>

using Pacing::AdaptiveHeadroomController;
using Pacing::HeadroomDecision;
using Pacing::HeadroomMode;
using Pacing::HeadroomSample;

namespace
{
bool Near(double a, double b, double eps = 1e-6)
{
	return std::fabs(a - b) <= eps;
}

void TestOffAndNativeYield()
{
	AdaptiveHeadroomController c;
	c.SetMode(HeadroomMode::Off);
	HeadroomSample s{};
	s.origProxyMs = 6.0;
	s.baseDtMs = 16.6;
	s.gpuTrusted = true;
	s.gpuUtilPct = 98.0f;
	auto d = c.Update(s);
	assert(Near(d.sleepMs, 0.0));
	assert(!d.yieldedToNative);

	c.SetMode(HeadroomMode::Auto);
	for (int i = 0; i < 12; ++i)
		d = c.Update(s);
	assert(d.sleepMs > 0.0);

	s.nativeLimiterActive = true;
	d = c.Update(s);
	assert(d.yieldedToNative);
	assert(Near(d.sleepMs, 0.0));
	assert(Near(c.SleepMs(), 0.0));
}

void TestPerKZeroMeanCenteringAndFade()
{
	AdaptiveHeadroomController c;
	c.SetMode(HeadroomMode::Auto);
	HeadroomSample s{};
	s.baseDtMs = 16.6;
	s.gpuTrusted = true;
	s.gpuUtilPct = 96.0f;

	HeadroomDecision lastK2{};
	HeadroomDecision lastK3{};
	for (int i = 0; i < 40; ++i)
	{
		s.adaptK = (i % 2 == 0) ? 2 : 3;
		s.origProxyMs = (s.adaptK == 2) ? 4.47 : 2.68;
		const auto d = c.Update(s);
		if (s.adaptK == 2)
			lastK2 = d;
		else
			lastK3 = d;
	}
	// Structural step is 1.79 ms; centered difference must be much smaller than raw step.
	const double rawDiff = std::fabs(4.47 - 2.68);
	const double centeredDiff = std::fabs(lastK2.effProxyMs - lastK3.effProxyMs);
	assert(centeredDiff < rawDiff * 0.25);

	// Stay on K=3 for >24 frames so K=2 fades out of the recency window completely.
	s.adaptK = 3;
	s.origProxyMs = 2.68;
	HeadroomDecision afterFade{};
	for (int i = 0; i < 28; ++i)
		afterFade = c.Update(s);
	assert(Near(afterFade.effProxyMs, 2.68, 1e-3));
}

void TestWarmupAndGpuStarvationBackoff()
{
	AdaptiveHeadroomController c;
	c.SetMode(HeadroomMode::Auto);
	HeadroomSample s{};
	s.origProxyMs = 5.5;
	s.baseDtMs = 16.6;
	s.gpuTrusted = true;
	s.gpuUtilPct = 97.0f;

	// First 5 frames are warmup: no upward sleep ramp.
	for (int i = 0; i < 5; ++i)
	{
		const auto d = c.Update(s);
		assert(Near(d.sleepMs, 0.0));
	}
	// Frame 6 completes warmup and starts ramping upward.
	const auto d6 = c.Update(s);
	assert(d6.sleepMs > 0.0);

	// Build up meaningful sleep.
	for (int i = 0; i < 15; ++i)
		(void)c.Update(s);
	const double sleepBefore = c.SleepMs();
	const double baseBefore = c.AutoBaseMs();
	assert(sleepBefore > 1.0);

	// GPU starvation forces immediate backoff and relaxes auto base headroom.
	s.gpuUtilPct = 70.0f;
	const auto starved = c.Update(s);
	assert(starved.backoffTriggered);
	assert(starved.sleepMs < sleepBefore);
	assert(c.AutoBaseMs() > baseBefore);
}

void TestUnderflowAndOutlierDecay()
{
	AdaptiveHeadroomController c;
	c.SetMode(HeadroomMode::Auto);
	HeadroomSample s{};
	s.origProxyMs = 5.5;
	s.baseDtMs = 16.6;
	s.adaptK = 3;
	s.gpuTrusted = true;
	s.gpuUtilPct = 97.0f;

	for (int i = 0; i < 20; ++i)
		(void)c.Update(s);
	const double peakSleep = c.SleepMs();
	assert(peakSleep > 1.0);

	// Repeated deep underflow collapses sleep.
	s.origProxyMs = 0.2;
	auto u1 = c.Update(s);
	assert(u1.backoffTriggered);
	assert(u1.sleepMs < peakSleep);
	auto u2 = c.Update(s);
	assert(u2.sleepMs <= u1.sleepMs);

	// Re-ramp, then test moderate outlier (50 ms proxy -> half decay).
	s.origProxyMs = 5.5;
	for (int i = 0; i < 20; ++i)
		(void)c.Update(s);
	const double beforeHalf = c.SleepMs();
	assert(beforeHalf > 0.5);
	s.origProxyMs = 50.0;
	auto oHalf = c.Update(s);
	assert(oHalf.outlierDecayed);
	assert(Near(oHalf.sleepMs, beforeHalf * 0.50, 1e-6));

	// Hard stall (baseDtMs > 80 ms) zeros sleep immediately.
	s.origProxyMs = 5.0;
	s.baseDtMs = 120.0;
	auto oHard = c.Update(s);
	assert(oHard.outlierDecayed);
	assert(Near(oHard.sleepMs, 0.0));

	// NaN input must be rejected cleanly as outlier.
	s.origProxyMs = std::numeric_limits<double>::quiet_NaN();
	s.baseDtMs = 16.6;
	auto oNan = c.Update(s);
	assert(oNan.outlierDecayed);
	assert(std::isfinite(oNan.sleepMs));
}

void TestAutoHeadroomTighteningBounds()
{
	AdaptiveHeadroomController c;
	c.SetMode(HeadroomMode::Auto);
	HeadroomSample s{};
	s.origProxyMs = 4.0;
	s.baseDtMs = 16.6;
	s.gpuTrusted = true;
	s.gpuUtilPct = 95.0f;

	for (int i = 0; i < 60; ++i)
		(void)c.Update(s);
	assert(c.AutoTightenScore() >= 24);
	assert(c.AutoBaseMs() >= 1.75 - 1e-9);
	assert(c.AutoBaseMs() <= 2.20);
}
} // namespace

int main()
{
	TestOffAndNativeYield();
	TestPerKZeroMeanCenteringAndFade();
	TestWarmupAndGpuStarvationBackoff();
	TestUnderflowAndOutlierDecay();
	TestAutoHeadroomTighteningBounds();
	std::puts("adaptive_headroom_policy_test: PASS (5/5)");
	return 0;
}
