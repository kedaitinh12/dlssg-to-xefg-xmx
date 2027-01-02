#include "Plugin.h"
#include "Build.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Settings.h"
#include "SpeedTest.h"
#include "Timing.h"
#include "Util.h"
#include "XeFG.h"
#include "optiscaler_plugin.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <mutex>
#include <string>

namespace
{
	const OptiPluginApi* api = nullptr;
	OptiPlugin* self = nullptr;

	std::mutex mutex;
	Plugin::Status status;
	ULONGLONG reportedAt = 0;

	// No real frame for this long and frame generation is off
	constexpr ULONGLONG IdleAfterMs = 1000;

	// The tab's variants, besides Auto
	constexpr const char* StockName = "Stock";
	constexpr const char* DotName = "DP4a (AMD)";
	constexpr const char* CoopName = "Coop matrix";
	constexpr const char* CudaName = "Cuda (Nvidia)";

	const char* VariantName(WaveMatrix::Path path)
	{
		switch (path)
		{
		case WaveMatrix::Path::DotProduct: return DotName;
		case WaveMatrix::Path::CooperativeMatrix: return CoopName;
		case WaveMatrix::Path::Cuda: return CudaName;
		default: return StockName;
		}
	}

	// variable, 0 or 1, sets a tweak whatever its switch says, to compare them
	void SetTweak(std::atomic_bool& tweak, bool on, const char* variable)
	{
		tweak = !Plugin::options.stock && Settings::Switch(variable).value_or(on);
	}

	// What OptiScaler.ini has for a key, the default without OptiScaler
	bool Saved(const char* key, bool byDefault) { return api ? api->GetBool(self, key, byDefault) : byDefault; }
	int32_t Saved(const char* key, int32_t byDefault) { return api ? api->GetInt(self, key, byDefault) : byDefault; }

	// What a setting starts with: its variable, else what's saved, else the default
	bool Start(const char* variable, const char* key, bool byDefault)
	{
		return Settings::Switch(variable).value_or(Saved(key, byDefault));
	}

	void SetCleanUiStrength(int32_t percent) { Plugin::options.cleanUiStrength = std::clamp(percent, 0, 200); }

	// All of Plugin::options but the debug lines. The one place where they come from, besides the tab
	void Load()
	{
		using Plugin::WaveMatrices;
		auto& options = Plugin::options;
		options.stock = Settings::Switch("STOCK").value_or(false);

		// Always on, only variables turn them off. Not from the ini: the tab has no switch for them, so what older builds saved
		// there (QualityTweaks, PerformanceTweaks, Tweaks and the ones before) must not hold
		const bool tweaks = Settings::Switch("TWEAKS").value_or(true);
		SetTweak(options.sharpBlend, tweaks, "SHARP");
		SetTweak(options.cleanUi, tweaks, "CLEAN_UI");
		SetTweak(options.halfInputs, tweaks, "HALF_INPUTS");
		SetTweak(options.motionMap, tweaks, "MOTION_MAP");
		SetCleanUiStrength(Settings::Number("CLEAN_UI_STRENGTH").value_or(Saved("CleanUiStrength", 100)));
		if (const auto overlay = Settings::Switch("CLEAN_UI_OVERLAY"))
			options.cleanUiOverlay = *overlay;
		options.sharperEdge = !options.stock && Start("SHARPER_EDGE", "SharperEdge", true);
		SetTweak(options.shareFlows, true, "SHARE_FLOWS");
		options.uiInterpolation = Start("UI_INTERPOLATION", "UiInterpolation", true);

		options.multiFrame = Settings::Number("MODEL").value_or(Saved("Model", 18)) == 16;

		const auto variant = WaveMatrices(Settings::Number("VARIANT").value_or(Saved("WaveMatrices", int32_t(WaveMatrices::Auto))));
		if (options.stock)
			options.waveMatrices = WaveMatrices::Off;
		else
			options.waveMatrices = variant == WaveMatrices::Off || (variant >= WaveMatrices::CooperativeMatrix && variant <= WaveMatrices::Cuda)
				? variant : WaveMatrices::Auto;
	}

	// Without OptiScaler that's all, with it once more when it gives its API
	const bool loaded = (Load(), true);

	// The variable that holds a setting, empty where it's the tab's to change
	std::string Held(const char* variable)
	{
		const auto value = Settings::Variable(variable);
		return value ? std::format("DLSSG_TO_XEFG_{}={}", variable, *value) : "";
	}

	std::string HeldByStock() { return Plugin::options.stock ? Held("STOCK") : ""; }

	std::string Fixed(const std::string& held)
	{
		return held.empty() ? "" : std::format("Fixed by the environment variable {}.\n", held);
	}

	void Green(const char* text) { api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, text); }
	void Yellow(const char* text) { api->TextColored(1.0f, 0.8f, 0.3f, 1.0f, text); }
	void Red(const char* text) { api->TextColored(1.0f, 0.45f, 0.4f, 1.0f, text); }

	void DrawStatus()
	{
		// The evaluations are timed while someone looks at the result
		Timing::TabDrawn();

		Plugin::Status current;
		bool active;
		{
			std::scoped_lock lock(mutex);
			current = status;
			active = reportedAt != 0 && GetTickCount64() - reportedAt < IdleAfterMs;
		}

		const auto state = XeFG::State();
		auto logTooltip = [] { api->ItemTooltip(WritablePath(".log").c_str()); };

		api->Section("Status");

		if (state == XeFG::LoadState::Failed)
		{
			Red("No compatible libxess_fg.dll");
			logTooltip();
		}
		else if (active && current.failed)
		{
			Red(std::format("XeFG couldn't start{}{}", current.problem.empty() ? "" : ": ", current.problem).c_str());
			logTooltip();
		}
		else if (active)
		{
			if (current.problem.empty())
				Green(std::format("Generating {}x", current.generatedFrames + 1).c_str());
			else
			{
				Yellow(std::format("Not generating, real frames are repeated: {}", current.problem).c_str());
				logTooltip();
			}

			if (current.width)
				api->Text(std::format("{}x{} \xC2\xB7 {}{}", current.width, current.height,
					current.hudless ? "HUDless UI" : "UI interpolated", current.hdr16 ? " \xC2\xB7 16-bit HDR" : "").c_str());

			if (current.hdr16)
			{
				api->ItemTooltip("XeFG gets 16-bit HDR as HDR10 and its frames are converted back.\n"
								 "Real frames stay as the game made them.");
			}
		}
		else
		{
			api->TextDisabled("Idle");
		}

		api->TextDisabled(std::format("XeMFG for Linux, {}", Build::Name()).c_str());

		if (Plugin::options.stock)
		{
			Yellow("Plain XeFG, without anything of XeMFG");
			api->ItemTooltip(Fixed(HeldByStock()).c_str());
		}
		else
			api->TextDisabled("Quality and performance don't represent original XeFG");

		if (state != XeFG::LoadState::Loaded)
			return;

		const auto& library = XeFG::Library();
		auto line = std::format("XeFG {}.{}.{}", library.major, library.minor, library.patch);
		// The test changes what runs every few real frames
		const bool testing = SpeedTest::Running();

		if (active && !current.failed)
		{
			line += std::format(" \xC2\xB7 model {} \xC2\xB7 {}", current.model, VariantName(current.waveMatrix));
			// XeFG's own shaders run the other parts, all of them until the kernels are compiled
			if (const uint32_t ported = NetworkPort::PortedParts();
				current.waveMatrix != WaveMatrix::Path::None && ported < NetworkPort::Parts && !testing)
				line += std::format(" ({} of {} parts)", ported, NetworkPort::Parts);
		}

		api->Text(line.c_str());
		api->ItemTooltip(library.path.c_str());

		if (const auto time = Timing::Get(); active && !current.failed && time.generated && !testing)
		{
			api->Text(std::format("GPU time: {:.2f} ms per fake frame, {:.2f} ms per real frame", time.perGenerated,
				time.perReal).c_str());
			api->ItemTooltip("What frame generation takes on the GPU, the average of the last 60 real frames.\n"
							 "Measured while this menu is open. Compare settings with this, or better with the test below, not\n"
							 "with the frame rate.");
		}

		if (const auto progress = NetworkPort::Progress(); progress.total)
		{
			api->Text(std::format("Variant: preparing kernels {}/{}", progress.done, progress.total).c_str());
			api->ItemTooltip("Generated frames use XeFG's own shaders until the variant's kernels are compiled");
		}
	}

	void DrawSettings()
	{
		api->Section("Settings");

		// OptiScaler's Disabled is one switch, not a stack: every block that sets it ends it before the next one
		using Plugin::WaveMatrices;
		const bool noCoop = Plugin::cooperativeMatrices != Plugin::Support::Yes, noDot = Plugin::dotProducts != Plugin::Support::Yes,
			noCuda = Plugin::cuda != Plugin::Support::Yes, none = noCoop && noDot && noCuda;

		const bool defaultModel = []
			{
				std::scoped_lock lock(mutex);
				return status.model == 18;
			}();
		const std::string without = XeFG::WithoutMultiFrame();
		const char* const models[] = { "18 (default)", "16 (multi-frame)" };
		const bool missing[] = { false, !without.empty() };
		const std::string heldModel = Held("MODEL");
		int32_t model = Plugin::options.multiFrame && without.empty();
		api->Disabled(!heldModel.empty() || !without.empty());

		if (api->Combo("Model", &model, models, int32_t(std::size(models)), missing))
		{
			Plugin::options.multiFrame = model == 1;
			api->SetInt(self, "Model", model == 1 ? 16 : 18);
		}

		api->ItemTooltip((Fixed(heldModel) + "The network that makes the frames. Both are Intel's.\n"
			"18: what XeFG runs on other GPUs than Intel's. Faster, and the only one with Cleaner UI and Sharper edge.\n"
			"16: what XeFG runs on Intel's XMX, made for 3X and 4X. Takes longer, compare the two in your game.\n"
			"Games whose motion vectors have the jitter in them get 18 whatever is picked."
			+ (without.empty() ? "" : "\n  16 isn't there: " + without)).c_str());
		api->Disabled(false);

		const char* const items[] = { StockName, "Auto", DotName, CoopName, CudaName };
		constexpr WaveMatrices values[] = { WaveMatrices::Off, WaveMatrices::Auto, WaveMatrices::DotProduct, WaveMatrices::CooperativeMatrix,
			WaveMatrices::Cuda };
		const bool disabled[] = { false, none, noDot, noCoop, noCuda };
		std::string held = HeldByStock();
		if (held.empty())
			held = Held("VARIANT");
		// None of them runs without the port, whatever is picked
		const bool noPort = held.empty() && Settings::Off("PORT");
		if (noPort)
			held = Held("PORT");
		auto item = noPort ? 0 : int32_t(std::ranges::find(values, Plugin::options.waveMatrices.load()) - values);

		api->Disabled(none || !held.empty());

		if (api->Combo("Variant", &item, items, int32_t(std::size(items)), disabled))
		{
			// Still under the item's older name, for the settings people have
			Plugin::options.waveMatrices = values[item];
			api->SetInt(self, "WaveMatrices", int32_t(values[item]));
		}

		api->ItemTooltip((Fixed(held) + (none
			? "This GPU or driver can't run any of XeMFG's own kernels, so XeFG's shaders run"
			: "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, Coop matrix on RDNA3 and RDNA4, DP4a on RDNA2 and where RADV has no matrices.\n"
			  "DP4a: INT8 dot products.\n"
			  "Coop matrix: INT8 matrices, needs VK_EXT_cooperative_matrix_maintenance1.\n"
			  "Cuda: the tensor cores of Nvidia RTX GPUs.\n"
			  "Changing it recreates XeFG's context.")).c_str());
		api->Disabled(false);

		const std::string cleanUi = !defaultModel ? "Only for model 18." : !Plugin::options.uiInterpolation ? "Only for interpolated UI, turn on UI interpolation."
			: !Plugin::options.cleanUi ? "Off by an environment variable."
			: Plugin::options.cleanUiStrength == 0 ? "Off, its strength is 0."
			: Plugin::cleanUiRan ? "It ran in the last fake frame."
			: "It didn't run in the last fake frame. It needs MVs smaller than the output.";

		int32_t strength = Plugin::options.cleanUiStrength;
		held = HeldByStock().empty() ? Held("CLEAN_UI_STRENGTH") : HeldByStock();
		const bool cleans = Plugin::options.cleanUi && Plugin::options.uiInterpolation && defaultModel;
		api->Disabled(!cleans || !held.empty());

		if (api->SliderInt("Cleaner UI strength", &strength, 0, 200, "%d%%"))
		{
			SetCleanUiStrength(strength);
			api->SetInt(self, "CleanUiStrength", Plugin::options.cleanUiStrength);
		}

		api->ItemTooltip((Fixed(held) + "UI that stands still over a moving scene no longer fades or flickers in fake frames.\n"
			"100% is the default, 0% is off. Higher finds more UI, like see-through panels, but may take parts of the scene for UI.\n"
			"Show colors what it finds.\n  " + cleanUi).c_str());
		api->Disabled(false);

		// The label is short, the slider's is on the line too
		api->SameLine();
		bool overlay = Plugin::options.cleanUiOverlay;
		api->Disabled(!cleans);

		if (api->Checkbox("Show", &overlay))
			Plugin::options.cleanUiOverlay = overlay;

		api->ItemTooltip(("Colors what Cleaner UI marked, only in fake frames, so it flickers. Not saved.\n"
			"Green: UI that is held. Yellow: marked too, but it changes or is next to UI, XeFG interpolates it.\n"
			"Purple: a see-through panel, taken off the scene and put back. Blue: scene that a copy of the UI is kept out of.\n  " + cleanUi).c_str());
		api->Disabled(false);

		bool sharperEdge = Plugin::options.sharperEdge;
		held = HeldByStock().empty() ? Held("SHARPER_EDGE") : HeldByStock();
		api->Disabled(!held.empty() || !defaultModel);

		if (api->Checkbox("Sharper edge", &sharperEdge))
		{
			Plugin::options.sharperEdge = sharperEdge;
			api->SetBool(self, "SharperEdge", sharperEdge);
		}

		api->ItemTooltip((Fixed(held) + "Less blur near the edges of the screen in fake frames. Clearer in motion, but the line where\n"
			"the detail ends can be easier to see.").c_str());
		api->Disabled(false);

		// Without a HUDless image the UI is interpolated whatever the setting says
		const bool hudlessProvided = Plugin::hudlessProvided;
		bool uiInterpolation = !hudlessProvided || Plugin::options.uiInterpolation;
		held = Held("UI_INTERPOLATION");
		api->Disabled(!hudlessProvided || !held.empty());

		if (api->Checkbox("UI interpolation", &uiInterpolation))
		{
			Plugin::options.uiInterpolation = uiInterpolation;
			api->SetBool(self, "UiInterpolation", uiInterpolation);
		}

		api->ItemTooltip((Fixed(held) + (hudlessProvided
			? "The UI is interpolated together with the scene. Turn off to take it from the game's\n"
			  "HUDless image instead, so it isn't warped, if that image is correct."
			: "The UI is interpolated together with the scene.\n"
			  "The game gives no HUDless image to take it from instead.")).c_str());
		api->Disabled(false);

		bool debugLines = Plugin::options.debugLines;

		if (api->Checkbox("Debug lines", &debugLines))
			Plugin::options.debugLines = debugLines;

		api->ItemTooltip("XeFG draws debug lines into the frames it generated. Not saved.");
	}

	// To mark and copy: there is no clipboard in OptiScaler's API
	void CopyableText(const char* label, const std::string& text)
	{
		static char buffer[2048];
		snprintf(buffer, sizeof(buffer), "%s", text.c_str());
		api->InputText(label, buffer, sizeof(buffer));
		api->ItemTooltip(text.c_str());
	}

	void DrawTest()
	{
		api->Section("Please test");
		const auto view = SpeedTest::Get();

		if (view.state == SpeedTest::State::Idle)
		{
			api->Text("What each speedup is worth on your GPU, measured in about a minute while you play.");
			api->Text("The numbers people post decide what gets turned on for GPUs like theirs.");
			if (api->Button(view.line.empty() ? "Run test" : "Run it again##Run test"))
				SpeedTest::Start();
			api->ItemTooltip("Close the menu and keep playing, in a scene that stays about the same. The image may change a little\n"
							 "every few frames. It ends by itself and your settings stay as they are.");
			if (!view.message.empty())
				api->TextDisabled(view.message.c_str());
		}
		else
		{
			api->Text(view.state == SpeedTest::State::Waiting ? "Waiting for fake frames, close the menu and play"
				: view.state == SpeedTest::State::Preparing ? "Preparing, keep playing"
				: std::format("Testing, {:.0f}%, about {} s left, keep playing", view.progress * 100.0f, view.seconds).c_str());
			if (api->Button("Stop"))
				SpeedTest::Stop();
		}

		if (!view.line.empty())
		{
			api->Separator();
			api->TextDisabled(view.what.c_str());
			for (const auto& row : view.rows)
			{
				if (row.ms)
					api->Text(std::format("{}: {:.2f} ms per real frame{}{}", row.name, row.ms, row.difference.empty() ? "" : ", ",
						row.difference).c_str());
				else
					Yellow(std::format("{}: {}", row.name, row.difference).c_str());
			}
			api->Text(std::format("Noise: {}{}", view.noise, view.noisy ? ", run it again in a steadier scene if you can" : "").c_str());
			api->ItemTooltip("How far the same settings are apart when they're measured twice. Smaller differences say nothing.");
			CopyableText("Line 1", view.line);
			if (!view.passes.empty())
				CopyableText("Line 2", view.passes);
			api->Text("Click a line, Ctrl+A, Ctrl+C. They are in the log too, its path:");
			api->TextDisabled(WritablePath(".log").c_str());
			api->Text("Please post both lines with the game's name, at");
			api->Text("github.com/kedaitinh12/dlssg-to-xefg-xmx/issues");
		}
	}

	void DrawTab(void*)
	{
		DrawStatus();
		DrawSettings();
		DrawTest();
	}
} // namespace

void Plugin::Report(const Status& reported)
{
	std::scoped_lock lock(mutex);
	status = reported;
	reportedAt = GetTickCount64();
}

extern "C" __attribute__((visibility("default"))) bool OptiPluginInit(const OptiPluginApi* optiApi, OptiPlugin* plugin)
{
	api = optiApi;
	self = plugin;

	Log::Info("OptiScaler plugin API version {}", api->version);

	Load();

	return api->RegisterTab(self, "XeMFG", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
