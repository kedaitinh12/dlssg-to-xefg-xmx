// SPDX-License-Identifier: GPL-3.0-or-later
#include "Upscaler.h"

#include "Front.h"
#include "Surfaces.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <memory>
#include <mutex>

namespace xemfg_standalone
{
namespace
{
struct Trials
{
	std::mutex mutex;
	std::vector<std::pair<std::wstring, std::unique_ptr<choice_trial::Trial>>> all;
}& gTrials = *new Trials; // the process may end in a call

choice_trial::Trial* TrialOf(const std::wstring& folder) noexcept
{
	try
	{
		std::scoped_lock lock(gTrials.mutex);
		for (const auto& [of, trial] : gTrials.all)
			if (of == folder)
				return trial.get();
		auto made = std::make_unique<choice_trial::Trial>();
		uint64_t ended = 0u;
		made->Open(folder, ended);
		if (ended != 0u)
			FrontLog("super resolution: the last game ended with %s, which hadn't worked before", NameOf(static_cast<Sr>((std::min)(static_cast<uint32_t>(ended >> 32u), kSrs - 1u))));
		return gTrials.all.emplace_back(folder, std::move(made)).second.get();
	}
	catch (...)
	{
		return nullptr;
	}
}
} // namespace

void Upscaler::ProcessEnds() noexcept
{
	if (!gTrials.mutex.try_lock())
		return;
	for (const auto& one : gTrials.all)
		one.second->ProcessEnds();
	gTrials.mutex.unlock();
}

void Upscaler::Open(ID3D12Device* d, std::wstring dlls, Sr wanted, uint32_t kind, uint32_t sharpness, SrExtras extras) noexcept
{
	Close();
	device = d;
	folder = std::move(dlls);
	trial = TrialOf(folder);
	Select(wanted, kind, sharpness, extras);
}

void Upscaler::Close() noexcept
{
	if (backend && trial)
	{
		backend.reset();
		trial->End();
	}
	backend.reset();
	sharpener.reset();
	steadier.reset();
	lamp.reset();
	cleaner.reset();
	dull = shaky = dark = asTheyAre = false;
	brokenPictures = 0u;
	sayAt = 1u;
	unlit = true;
	steadied = hasty = 0u;
	last = 0u;
	retired.clear();
	made = Sr::Off;
	instead.clear();
	ended = nullptr;
	sizesChange = false;
	std::fill(std::begin(before), std::end(before), 0u);
}

void Upscaler::Retire(std::shared_ptr<void> old) noexcept
{
	if (old)
		retired.emplace_back(std::move(old), calls + kFramesInFlight);
}

void Upscaler::Sharpen(const OptiUpscale& u)
{
	const uint32_t wanted = sharp.load(std::memory_order_relaxed);
	if (wanted == 0u || dull)
		return;
	if (sharpener && !sharpener->Fits(u))
		Retire(std::move(sharpener));
	std::string why;
	if (!sharpener && !(sharpener = MakeSharpener(device, u, why)))
	{
		dull = true;
		FrontLog("super resolution: without sharpening, %s", why.c_str());
		return;
	}
	sharpener->Strength(static_cast<float>(wanted) / 100.0f);
	sharpener->Record(u, why);
}

// For the passes around the upscaler, when one is asked for. Null: without them
SrSteadier* Upscaler::Steadier(const OptiUpscale& u, const SrExtras& extras)
{
	if (!extras.Any() || shaky)
		return nullptr;
	++steadied;
	if (steadier && !steadier->Fits(u))
	{
		Retire(std::move(steadier));
		// All that it has is made anew then. Each time for a game that draws another size in nearly every frame, that is slower than it is worth
		hasty = steadied < 30u ? hasty + 1u : 0u;
		steadied = 0u;
		if (hasty >= 4u)
		{
			shaky = true;
			FrontLog("super resolution: its trails and blinking dots stay, the game draws another size too often");
			return nullptr;
		}
	}
	std::string why;
	if (!steadier && !(steadier = MakeSteadier(device, u, why)))
	{
		shaky = true;
		FrontLog("super resolution: its trails and blinking dots stay, %s", why.c_str());
	}
	return steadier.get();
}

// Before everything else, so that nothing gets a number that is none
void Upscaler::Clean(OptiUpscale& u)
{
	if (!clean.load(std::memory_order_relaxed) || asTheyAre)
		return;
	if (cleaner && !cleaner->Fits(u))
		Retire(std::move(cleaner));
	std::string why;
	if (!cleaner && !(cleaner = MakeCleaner(device, u, why)))
	{
		asTheyAre = true;
		FrontLog("super resolution: broken pixels stay, %s", why.c_str());
		return;
	}
	const SrCleaner::Found found = cleaner->Before(u);
	if (found.pixels == 0u && found.vectors == 0u)
		return;
	if (++brokenPictures == sayAt) // the first, the tenth, the hundredth ...
	{
		sayAt *= 10u;
		FrontLog("super resolution: the game's picture had pixels that are no number and got what is around them: %u, and %u motion vectors. Picture %llu of that kind",
			found.pixels, found.vectors, static_cast<unsigned long long>(brokenPictures));
	}
}

// The light and the shade between what is on the screen, where they are asked for: u has the picture with them then
void Upscaler::Light(OptiUpscale& u)
{
	const auto choice = xemfg_ssgi::Choice::Unpack(light.load(std::memory_order_relaxed));
	const bool anew = std::exchange(unlit, true);
	if (!choice.Any() || dark || u.renderWidth < xemfg_ssgi::Ssgi::kLeast || u.renderHeight < xemfg_ssgi::Ssgi::kLeast)
		return;
	const auto resource = [](const OptiFgTexture& t) { return static_cast<ID3D12Resource*>(t.resource); };
	xemfg_ssgi::Inputs in;
	in.list = static_cast<ID3D12GraphicsCommandList*>(u.commandList);
	in.color = resource(u.color);
	in.depth = resource(u.depth);
	in.motion = resource(u.motion);
	in.colorState = static_cast<D3D12_RESOURCE_STATES>(u.color.state);
	in.depthState = static_cast<D3D12_RESOURCE_STATES>(u.depth.state);
	in.motionState = static_cast<D3D12_RESOURCE_STATES>(u.motion.state);
	in.width = in.motionWidth = u.renderWidth;
	in.height = in.motionHeight = u.renderHeight;
	in.motionScaleX = u.motionScaleX;
	in.motionScaleY = u.motionScaleY;
	in.inverted = (u.flags & OptiUpscale_InvertedDepth) != 0u;
	in.linear = (u.flags & OptiUpscale_Hdr) != 0u || Float(ViewFormat(in.color->GetDesc().Format));
	in.restart = anew || (u.flags & OptiUpscale_Reset) != 0u;
	// Where 1 is near the scene feed has the two planes the other way round
	in.nearPlane = (std::min)(u.cameraNear, u.cameraFar);
	in.farPlane = (std::max)(u.cameraNear, u.cameraFar);
	in.verticalFov = u.cameraVerticalFov;
	surfaces::Drawn drawn;
	if (const auto take = surfaces::take.load(std::memory_order_acquire); take && choice.own)
		drawn = take(device, u.renderWidth, u.renderHeight);
	in.normals = drawn.normals.Get();
	in.material = drawn.material.Get();
	in.normalsState = in.materialState = drawn.state;
	if (lamp && !lamp->Fits(in))
		Retire(std::move(lamp));
	std::string why;
	if (!lamp && !(lamp = xemfg_ssgi::Ssgi::Make(device, in, why)))
	{
		dark = true;
		FrontLog("super resolution: without light from what is on the screen, %s", why.c_str());
		return;
	}
	ID3D12Resource* const lit = lamp->Record(in, choice.AsSettings());
	if (!lit)
		return;
	unlit = false;
	// Once, and again when it has turned over
	if (const auto agreed = lamp->Agreed(); choice.own && agreed.known && (!agrees || (agreed.agree > 0.6f) != *agrees))
	{
		agrees = agreed.agree > 0.6f;
		FrontLog("super resolution: the game's own normals %s the depth: %.2f, the camera's turn by %.2f, in %.2f of the picture", *agrees ? "agree with" : "are left alone, they don't agree with",
			agreed.agree, agreed.sure, agreed.share);
	}
	u.color.resource = lit;
	u.color.state = static_cast<uint32_t>(xemfg_ssgi::Ssgi::kState);
}

uint32_t Upscaler::Run(const OptiUpscale& asIs, std::string& why)
{
	OptiUpscale u = asIs;
	const uint64_t now = GetTickCount64();
	if (last != 0u && now - last > kPauseMs)
		u.flags |= OptiUpscale_Reset; // a menu or a loading screen was in between
	last = now;
	++calls;
	std::erase_if(retired, [&](const auto& r) { return calls >= r.second; });
	if (!device || !u.commandList || !u.color.resource || !u.depth.resource || !u.motion.resource || !u.output.resource || u.renderWidth == 0u || u.renderHeight == 0u ||
		u.output.width < u.renderWidth || u.output.height < u.renderHeight)
	{
		why = "a texture or a size is missing";
		return OptiUpscaleResult_Failed;
	}
	auto wanted = static_cast<Sr>((std::min)(asked.load(std::memory_order_relaxed), kSrs - 1u));
	if (wanted == Sr::Off)
	{
		why = "it is off";
		return OptiUpscaleResult_Failed;
	}
	const uint32_t sizes[4] = { u.output.width, u.output.height, u.renderWidth, u.renderHeight };
	if (std::equal(sizes, sizes + 2, before) && !std::equal(sizes + 2, sizes + 4, before + 2))
		sizesChange = true;
	std::copy(sizes, sizes + 4, before);
	uint32_t kind = wanted == Sr::Dlss || wanted == Sr::Fsr ? preset.load(std::memory_order_relaxed) : 0u;
	uint64_t choice = ChoiceOf(wanted, kind);
	const char* const refused = trial && trial->Instead(choice) != choice ? NameOf(wanted) : nullptr;
	if (refused)
	{
		choice = trial->Instead(choice);
		wanted = choice == 0u ? Sr::Ditto : static_cast<Sr>((std::min)(static_cast<uint32_t>(choice >> 32u), kSrs - 1u));
		kind = static_cast<uint32_t>(choice);
	}
	if (refused && !ended)
		FrontLog("super resolution: %s ended the last game, so %s does it instead. Pick another one in the menu and then it again for another try", refused, NameOf(wanted));
	ended = refused;
	if (backend && (made != wanted || madePreset != kind || !backend->Fits(u)))
		Retire(std::move(backend));
	if (!backend)
	{
		std::string reason;
		if (trial)
			trial->Begin(choice);
#ifdef _WIN64
		if (wanted == Sr::Xess)
			backend = MakeXess(device, u, folder, reason);
		else if (wanted == Sr::Fsr)
			backend = MakeFsr(device, u, folder, sizesChange, reason, kind);
		else if (wanted == Sr::Dlss)
			backend = MakeDlss(device, u, folder, kind, reason);
#else
		if (wanted != Sr::Ditto)
			reason = "its maker has no 32-bit dll, and this game is 32-bit";
#endif
		if (reason != instead && !reason.empty())
			FrontLog("super resolution: %s: %s. DittoSR does it instead", NameOf(wanted), reason.c_str());
		instead = reason;
		if (!backend)
		{
			if (trial)
				trial->End();
			backend = MakeDittoSr(device, u, reason);
		}
		made = wanted;
		madePreset = kind;
		if (!backend)
		{
			why = reason;
			return OptiUpscaleResult_Failed;
		}
		FrontLog("super resolution: %s, %ux%u to %ux%u%s", backend->Name(), u.renderWidth, u.renderHeight, u.output.width, u.output.height,
			(u.flags & OptiUpscale_Hdr) ? ", HDR" : "");
	}
	// XEMFG_STANDALONE_JITTER: the camera's offset that the upscaler is told, for a test that knows what it has to be
	wchar_t path[MAX_PATH]{};
	std::FILE* f = nullptr;
	if (GetEnvironmentVariableW(L"XEMFG_STANDALONE_JITTER", path, MAX_PATH) != 0u && _wfopen_s(&f, path, L"a") == 0 && f)
	{
		std::fprintf(f, "%.4f,%.4f\n", u.jitterX, u.jitterY);
		std::fclose(f);
	}
	Clean(u);
	Light(u);
	const SrExtras extras{ trails.load(std::memory_order_relaxed), (std::min)(steady.load(std::memory_order_relaxed), 100u), {} };
	SrSteadier* const around = Steadier(u, extras);
	OptiUpscale given = u;
	if (around && extras.trails)
		around->Before(given);
	const uint32_t result = backend->Record(given, why);
	if (result == OptiUpscaleResult_Evaluated)
	{
		if (trial)
			trial->Ran(choice);
		if (around)
			around->Behind(u, extras.trails, static_cast<float>(extras.steady) / 100.0f);
		Sharpen(u);
	}
	if (around)
		around->Next();
	return result;
}

uint32_t Upscaler::Upscale(void* context, const OptiUpscale* upscale, OptiUpscaleInfo* info)
{
	auto& self = *static_cast<Upscaler*>(context);
	std::string why;
	uint32_t result = OptiUpscaleResult_Failed;
	running = true;
	try
	{
		if (upscale && upscale->size >= sizeof(OptiUpscale))
			result = self.Run(*upscale, why);
	}
	catch (...)
	{
		why = "out of memory";
	}
	running = false;
	if (info && info->size >= sizeof(OptiUpscaleInfo))
	{
		const char* const name = self.backend ? self.backend->Name() : "";
		if (self.ended)
			std::snprintf(info->upscaler, sizeof(info->upscaler), "%s (%s ended the last game)", name, self.ended);
		else
			std::snprintf(info->upscaler, sizeof(info->upscaler), "%s", name);
		std::snprintf(info->why, sizeof(info->why), "%s", why.c_str());
	}
	return result;
}

void Upscaler::Release(void* context)
{
	running = true;
	static_cast<Upscaler*>(context)->Close();
	running = false;
}

} // namespace xemfg_standalone
