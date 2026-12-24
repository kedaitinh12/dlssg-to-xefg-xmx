// SPDX-License-Identifier: GPL-3.0-or-later
#include "Upscaler.h"

#include "Front.h"

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace xemfg_standalone
{

void Upscaler::Open(ID3D12Device* d, std::wstring dlls, Sr wanted) noexcept
{
	Close();
	device = d;
	folder = std::move(dlls);
	Select(wanted);
}

void Upscaler::Close() noexcept
{
	backend.reset();
	retired.clear();
	made = Sr::Off;
	instead.clear();
}

void Upscaler::Retire() noexcept
{
	if (backend)
		retired.emplace_back(std::move(backend), calls + kFramesInFlight);
	backend = nullptr;
}

uint32_t Upscaler::Run(const OptiUpscale& u, std::string& why)
{
	++calls;
	std::erase_if(retired, [&](const auto& r) { return calls >= r.second; });
	if (!device || !u.commandList || !u.color.resource || !u.depth.resource || !u.motion.resource || !u.output.resource || u.renderWidth == 0u || u.renderHeight == 0u ||
		u.output.width < u.renderWidth || u.output.height < u.renderHeight)
	{
		why = "a texture or a size is missing";
		return OptiUpscaleResult_Failed;
	}
	const auto wanted = static_cast<Sr>((std::min)(asked.load(std::memory_order_relaxed), kSrs - 1u));
	if (wanted == Sr::Off)
	{
		why = "it is off";
		return OptiUpscaleResult_Failed;
	}
	if (backend && (made != wanted || !backend->Fits(u)))
		Retire();
	if (!backend)
	{
		std::string reason;
		if (wanted == Sr::Xess)
			backend = MakeXess(device, u, folder, reason);
		else if (wanted == Sr::Fsr)
			backend = MakeFsr(device, u, folder, reason);
		if (reason != instead && !reason.empty())
			FrontLog("super resolution: %s: %s. DittoSR does it instead", wanted == Sr::Xess ? "XeSS" : "FSR", reason.c_str());
		instead = reason;
		if (!backend)
			backend = MakeDittoSr(device, u, reason);
		made = wanted;
		if (!backend)
		{
			why = reason;
			return OptiUpscaleResult_Failed;
		}
		FrontLog("super resolution: %s, %ux%u to %ux%u%s", backend->Name(), u.renderWidth, u.renderHeight, u.output.width, u.output.height,
			(u.flags & OptiUpscale_Hdr) ? ", HDR" : "");
	}
	return backend->Record(u, why);
}

uint32_t Upscaler::Upscale(void* context, const OptiUpscale* upscale, OptiUpscaleInfo* info)
{
	auto& self = *static_cast<Upscaler*>(context);
	std::string why;
	uint32_t result = OptiUpscaleResult_Failed;
	try
	{
		if (upscale && upscale->size >= sizeof(OptiUpscale))
			result = self.Run(*upscale, why);
	}
	catch (...)
	{
		why = "out of memory";
	}
	if (info && info->size >= sizeof(OptiUpscaleInfo))
	{
		std::snprintf(info->upscaler, sizeof(info->upscaler), "%s", self.backend ? self.backend->Name() : "");
		std::snprintf(info->why, sizeof(info->why), "%s", why.c_str());
	}
	return result;
}

void Upscaler::Release(void* context) { static_cast<Upscaler*>(context)->Close(); }

} // namespace xemfg_standalone
