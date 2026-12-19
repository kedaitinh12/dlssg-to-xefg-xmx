#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

namespace init_timing
{
	inline double TicksToMs(int64_t ticks, int64_t freq) noexcept
	{
		if (ticks <= 0 || freq <= 0)
			return 0.0;
		return (static_cast<double>(ticks) * 1000.0) / static_cast<double>(freq);
	}

	inline double DeltaMs(int64_t startTicks, int64_t endTicks, int64_t freq) noexcept
	{
		if (startTicks <= 0 || endTicks <= startTicks || freq <= 0)
			return 0.0;
		return TicksToMs(endTicks - startTicks, freq);
	}

	struct Fields
	{
		bool recreate = false;
		double totalMs = 0.0;
		double xefgLoadMs = 0.0;
		double modelPortMs = 0.0;
		double cudaInstallMs = 0.0;
		double wmmaInstallMs = 0.0;
		double preContextMs = 0.0;
		double hudPipelinesMs = 0.0;
		double xefgCreateMs = 0.0;
		double xefgInitMs = 0.0;
		bool hasWmmaDeferred = false;
		double wmmaDeferredMs = 0.0;
	};

	inline double ClampNonNeg(double v) noexcept
	{
		return (v > 0.0) ? v : 0.0;
	}

	inline double ComputeOtherMs(const Fields& f) noexcept
	{
		const double total = ClampNonNeg(f.totalMs);
		double known = ClampNonNeg(f.preContextMs)
			+ ClampNonNeg(f.hudPipelinesMs)
			+ ClampNonNeg(f.xefgCreateMs)
			+ ClampNonNeg(f.xefgInitMs);
		if (!f.recreate)
		{
			known += ClampNonNeg(f.xefgLoadMs)
				+ ClampNonNeg(f.modelPortMs)
				+ ClampNonNeg(f.cudaInstallMs)
				+ ClampNonNeg(f.wmmaInstallMs);
		}
		if (f.hasWmmaDeferred)
			known += ClampNonNeg(f.wmmaDeferredMs);
		return std::max(0.0, total - known);
	}

	inline std::string FormatInitTimingJson(const Fields& f)
	{
		const double total = ClampNonNeg(f.totalMs);
		const double preContext = ClampNonNeg(f.preContextMs);
		const double hudPipelines = ClampNonNeg(f.hudPipelinesMs);
		const double xefgCreate = ClampNonNeg(f.xefgCreateMs);
		const double xefgInit = ClampNonNeg(f.xefgInitMs);
		const double wmmaDeferred = ClampNonNeg(f.wmmaDeferredMs);
		const double other = ComputeOtherMs(f);

		char buf[512]{};
		if (!f.recreate)
		{
			const double xefgLoad = ClampNonNeg(f.xefgLoadMs);
			const double modelPort = ClampNonNeg(f.modelPortMs);
			const double cudaInstall = ClampNonNeg(f.cudaInstallMs);
			const double wmmaInstall = ClampNonNeg(f.wmmaInstallMs);
			if (f.hasWmmaDeferred)
			{
				std::snprintf(buf, sizeof(buf),
					"{\"plugin_to_ready_ms\":%.2f,\"xefg_load\":%.2f,\"model_port\":%.2f,"
					"\"cuda_install\":%.2f,\"wmma_install\":%.2f,\"pre_context\":%.2f,"
					"\"hud_pipelines\":%.2f,\"xefg_create\":%.2f,\"xefg_init\":%.2f,"
					"\"wmma_deferred_ms\":%.2f,\"other\":%.2f}",
					total, xefgLoad, modelPort, cudaInstall, wmmaInstall,
					preContext, hudPipelines, xefgCreate, xefgInit, wmmaDeferred, other);
			}
			else
			{
				std::snprintf(buf, sizeof(buf),
					"{\"plugin_to_ready_ms\":%.2f,\"xefg_load\":%.2f,\"model_port\":%.2f,"
					"\"cuda_install\":%.2f,\"wmma_install\":%.2f,\"pre_context\":%.2f,"
					"\"hud_pipelines\":%.2f,\"xefg_create\":%.2f,\"xefg_init\":%.2f,"
					"\"other\":%.2f}",
					total, xefgLoad, modelPort, cudaInstall, wmmaInstall,
					preContext, hudPipelines, xefgCreate, xefgInit, other);
			}
		}
		else
		{
			if (f.hasWmmaDeferred)
			{
				std::snprintf(buf, sizeof(buf),
					"{\"recreate\":true,\"recreate_ms\":%.2f,\"pre_context\":%.2f,"
					"\"hud_pipelines\":%.2f,\"xefg_create\":%.2f,\"xefg_init\":%.2f,"
					"\"wmma_deferred_ms\":%.2f,\"other\":%.2f}",
					total, preContext, hudPipelines, xefgCreate, xefgInit, wmmaDeferred, other);
			}
			else
			{
				std::snprintf(buf, sizeof(buf),
					"{\"recreate\":true,\"recreate_ms\":%.2f,\"pre_context\":%.2f,"
					"\"hud_pipelines\":%.2f,\"xefg_create\":%.2f,\"xefg_init\":%.2f,"
					"\"other\":%.2f}",
					total, preContext, hudPipelines, xefgCreate, xefgInit, other);
			}
		}
		return std::string(buf);
	}
}
