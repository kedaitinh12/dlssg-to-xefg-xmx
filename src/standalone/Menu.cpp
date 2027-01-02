// SPDX-License-Identifier: GPL-3.0-or-later
#include "Menu.h"

#include "MenuPad.h"
#include "MenuWords.h"
#include "PluginBridge.h"
#include "../Log.h"
#include "../PerfOptions.h"
#include "../../third_party/imgui/imgui.h"
#include "../../third_party/imgui/imgui_internal.h"
#include "../../third_party/imgui/imgui_impl_dx12.h"

#include <Windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <string>

namespace xemfg_standalone
{
namespace ImGui = menu_words; // Dear ImGui, in the menu's language

namespace
{
constexpr uint32_t kDescriptors = 64u;
constexpr int kFramesInFlight = 4;

// Descriptors for ImGui's textures: a flag for each
struct Views
{
	std::array<bool, kDescriptors> used{};
	ID3D12DescriptorHeap* heap = nullptr;
	UINT size = 0u;
} gViews;

void TakeView(ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE* cpu, D3D12_GPU_DESCRIPTOR_HANDLE* gpu)
{
	uint32_t i = 0u;
	while (i + 1u < kDescriptors && gViews.used[i])
		++i;
	gViews.used[i] = true;
	*cpu = gViews.heap->GetCPUDescriptorHandleForHeapStart();
	*gpu = gViews.heap->GetGPUDescriptorHandleForHeapStart();
	cpu->ptr += static_cast<SIZE_T>(i) * gViews.size;
	gpu->ptr += static_cast<UINT64>(i) * gViews.size;
}
void GiveView(ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE cpu, D3D12_GPU_DESCRIPTOR_HANDLE)
{
	const SIZE_T i = (cpu.ptr - gViews.heap->GetCPUDescriptorHandleForHeapStart().ptr) / gViews.size;
	if (i < kDescriptors)
		gViews.used[i] = false;
}

ImGuiKey KeyOf(uint32_t vk) noexcept
{
	switch (vk)
	{
	case VK_TAB: return ImGuiKey_Tab;
	case VK_LEFT: return ImGuiKey_LeftArrow;
	case VK_RIGHT: return ImGuiKey_RightArrow;
	case VK_UP: return ImGuiKey_UpArrow;
	case VK_DOWN: return ImGuiKey_DownArrow;
	case VK_PRIOR: return ImGuiKey_PageUp;
	case VK_NEXT: return ImGuiKey_PageDown;
	case VK_HOME: return ImGuiKey_Home;
	case VK_END: return ImGuiKey_End;
	case VK_DELETE: return ImGuiKey_Delete;
	case VK_BACK: return ImGuiKey_Backspace;
	case VK_SPACE: return ImGuiKey_Space;
	case VK_RETURN: return ImGuiKey_Enter;
	case VK_ESCAPE: return ImGuiKey_Escape;
	default: break;
	}
	if (vk >= '0' && vk <= '9')
		return static_cast<ImGuiKey>(ImGuiKey_0 + static_cast<int>(vk - '0'));
	if (vk >= 'A' && vk <= 'Z')
		return static_cast<ImGuiKey>(ImGuiKey_A + static_cast<int>(vk - 'A'));
	return ImGuiKey_None;
}

// ImGui's colors are sRGB. On an HDR picture white is 200 nits
ImU32 Converted(ImU32 c, MenuColors to) noexcept
{
	const auto one = [to](float v) {
		const float linear = v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
		if (to == MenuColors::ScRgb)
			return linear; // at most 80 nits: more doesn't fit into 8 bits
		const float y = std::pow(linear * 200.0f / 10000.0f, 0.1593017578125f);
		return std::pow((0.8359375f + 18.8515625f * y) / (1.0f + 18.6875f * y), 78.84375f);
	};
	ImVec4 v = ImGui::ColorConvertU32ToFloat4(c);
	v.x = one(v.x);
	v.y = one(v.y);
	v.z = one(v.z);
	return ImGui::ColorConvertFloat4ToU32(v);
}

void Convert(ImDrawData* data, MenuColors to) noexcept
{
	ImU32 before = 0u, after = Converted(0u, to);
	for (ImDrawList* list : data->CmdLists)
		for (ImDrawVert& v : list->VtxBuffer)
		{
			if (v.col != before)
			{
				before = v.col;
				after = Converted(before, to);
			}
			v.col = after;
		}
}

void Tip(const char* text)
{
	if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
		ImGui::SetTooltip("%s", text);
}

// The three buttons and Undo. Those of the mod's own tab get here as well: they are the same ones
HostSettings* gPressed = nullptr; // the settings that the menu is drawn with

xefg_perf::PresetCounts PressHere(int preset)
{
	static HostSettings before;
	if (gPressed == nullptr)
		return {};
	const HostSettings now = *gPressed;
	if (preset == xefg_perf::kUndoPreset)
		*gPressed = before;
	else
	{
		*gPressed = WithPreset(now, static_cast<xefg_perf::Preset>(preset));
		before = now;
	}
	return Differences(now, *gPressed);
}

void PresetButtons()
{
	const auto press = [](int preset) {
		if (xefg_perf::gPress != nullptr)
			xefg_perf::gPress(preset); // and it comes back to PressHere
		else
			PressHere(preset);
	};
	for (int i = 0; i < xefg_perf::kPresets; ++i)
	{
		if (ImGui::Button(xefg_perf::kPresetTexts[i].name))
			press(i);
		ImGui::SameLine();
		ImGui::TextUnformatted(xefg_perf::kPresetTexts[i].says);
	}
	if (xefg_perf::gPresetUndo != nullptr)
	{
		if (ImGui::Button("Undo"))
			press(xefg_perf::kUndoPreset);
		ImGui::SameLine();
	}
	if (!xefg_perf::gPresetNews.empty())
		ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.4f, 1.0f), "%s", xefg_perf::gPresetNews.c_str());
	else if (xefg_perf::gPresetUndo != nullptr)
		ImGui::NewLine();
}

void LanguageRow()
{
	if (menu_language::Languages().size() < 2u)
		return; // no files: there is nothing to pick
	std::string names;
	for (const std::string& name : menu_language::Names())
		names.append(name).push_back('\0');
	int chosen = menu_language::ChosenIndex();
	if (::ImGui::Combo(menu_language::Label("Language").c_str(), &chosen, names.c_str()))
	{
		menu_language::Choose(menu_language::Languages()[static_cast<size_t>(chosen)].code);
		KeepPluginSetting("Language", menu_language::Chosen());
	}
	Tip("Of this menu and of the mod's own tab. What a language's file doesn't have stays in English. The files are in the folder languages beside the mod's\n"
		"dll, and README.txt there says how to add one.");
	if (menu_language::FontSays() == menu_language::Font::Lacks)
		ImGui::TextDisabled("None of Windows' fonts here has the letters of this language");
}

std::filesystem::path FontFile(const wchar_t* name)
{
	wchar_t windows[MAX_PATH]{};
	return GetWindowsDirectoryW(windows, MAX_PATH) != 0u ? std::filesystem::path(windows) / L"Fonts" / name : std::filesystem::path();
}

ImFont* AddFont(const std::filesystem::path& file, bool onTop)
{
	const std::u8string name = file.u8string();
	ImFontConfig config;
	config.MergeMode = onTop;
	return ImGui::GetIO().Fonts->AddFontFromFileTTF(reinterpret_cast<const char*>(name.c_str()), 18.0f, &config);
}

// Segoe UI has what is written with Latin, Greek or Cyrillic letters, Vietnamese too. For the others, and where Segoe UI isn't there (Wine), the
// first of Windows' fonts that has the rest is laid over it. Between two pictures
void FontFor(const std::string& code)
{
	static constexpr struct
	{
		const char* code; // whose font it is. The three write some of the same letters in other ways
		const wchar_t* file;
	} kFonts[] = { { "ja", L"YuGothR.ttc" }, { "ja", L"msgothic.ttc" }, { "ko", L"malgun.ttf" }, { "", L"tahoma.ttf" }, { "", L"arial.ttf" }, { "zh", L"msyh.ttc" }, { "zh", L"msjh.ttc" },
		{ "", L"msyh.ttc" }, { "", L"LeelawUI.ttf" } };
	const auto segoe = FontFile(L"segoeui.ttf");
	menu_language::Ranges letters = menu_language::LettersOfFile(segoe);
	if (letters.empty())
		letters = menu_language::LettersOfImGui();
	if (!code.empty() && !menu_language::Shows(code, letters))
		for (const auto& font : kFonts)
		{
			if (font.code[0] != '\0' && code.compare(0u, 2u, font.code) != 0)
				continue;
			const auto file = FontFile(font.file);
			menu_language::Ranges both = menu_language::LettersOfFile(file);
			both.insert(both.end(), letters.begin(), letters.end());
			if (menu_language::Shows(code, both) && AddFont(file, true))
			{
				letters = std::move(both);
				break;
			}
		}
	menu_language::SetLetters(std::move(letters));
	if (!code.empty())
		Log::Write("info", "standalone: the menu's language is " + code + ", " + std::to_string(menu_language::Lines()) + " lines, " +
			(menu_language::FontSays() == menu_language::Font::Fits ? "and the font has all of its letters" :
			menu_language::FontSays() == menu_language::Font::WithoutMarks ? "some letters without a mark" : "but the font hasn't its letters"));
}
} // namespace

bool Menu::Start(ID3D12Device* device, ID3D12CommandQueue* queue, DXGI_FORMAT format) noexcept
{
	if (context && madeFor == format)
		return true;
	Stop();
	D3D12_DESCRIPTOR_HEAP_DESC h{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kDescriptors, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0 };
	if (FAILED(device->CreateDescriptorHeap(&h, IID_PPV_ARGS(&heap))))
		return false;
	gViews = {};
	gViews.heap = heap.Get();
	gViews.size = device->GetDescriptorHandleIncrementSize(h.Type);

	context = ImGui::CreateContext();
	ImGui::SetCurrentContext(context);
	ImGuiIO& io = ImGui::GetIO();
	io.IniFilename = nullptr;
	io.LogFilename = nullptr;
	io.BackendPlatformName = "XeMFG standalone";
	io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
	ImGui::StyleColorsDark();
	ImGui::GetStyle().WindowRounding = 6.0f;
	ImGui::GetStyle().FrameRounding = 3.0f;
	if (std::error_code ec; !std::filesystem::exists(FontFile(L"segoeui.ttf"), ec) || !AddFont(FontFile(L"segoeui.ttf"), false))
		io.Fonts->AddFontDefault();
	fontFor.reset();

	ImGui_ImplDX12_InitInfo info{};
	info.Device = device;
	info.CommandQueue = queue;
	info.NumFramesInFlight = kFramesInFlight;
	info.RTVFormat = format;
	info.SrvDescriptorHeap = heap.Get();
	info.SrvDescriptorAllocFn = TakeView;
	info.SrvDescriptorFreeFn = GiveView;
	if (!ImGui_ImplDX12_Init(&info))
	{
		ImGui::DestroyContext(context);
		context = nullptr;
		heap.Reset();
		return false;
	}
	madeFor = format;
	return true;
}

void Menu::Stop() noexcept
{
	if (context)
	{
		ImGui::SetCurrentContext(context);
		ImGui_ImplDX12_Shutdown();
		ImGui::DestroyContext(context);
	}
	context = nullptr;
	heap.Reset();
	madeFor = DXGI_FORMAT_UNKNOWN;
}

void Menu::Feed(const Block& block, uint32_t width, uint32_t height) noexcept
{
	ImGuiIO& io = ImGui::GetIO();
	const uint32_t written = block.inputs.load(std::memory_order_acquire);
	if (written - taken > kInputs)
		taken = written - kInputs; // the older ones are gone
	const uint32_t cw = block.clientWidth.load(std::memory_order_relaxed), ch = block.clientHeight.load(std::memory_order_relaxed);
	const float sx = cw ? static_cast<float>(width) / static_cast<float>(cw) : 1.0f, sy = ch ? static_cast<float>(height) / static_cast<float>(ch) : 1.0f;
	for (; taken != written; ++taken)
	{
		const Input e = block.input[taken % kInputs];
		const auto at = [&] {
			io.AddMousePosEvent(static_cast<float>(static_cast<int16_t>(e.lParam & 0xFFFF)) * sx, static_cast<float>(static_cast<int16_t>((e.lParam >> 16) & 0xFFFF)) * sy);
		};
		switch (e.message)
		{
		case WM_MOUSEMOVE: at(); break;
		case WM_LBUTTONDOWN:
		case WM_LBUTTONDBLCLK: at(); io.AddMouseButtonEvent(0, true); break;
		case WM_LBUTTONUP: at(); io.AddMouseButtonEvent(0, false); break;
		case WM_RBUTTONDOWN:
		case WM_RBUTTONDBLCLK: at(); io.AddMouseButtonEvent(1, true); break;
		case WM_RBUTTONUP: at(); io.AddMouseButtonEvent(1, false); break;
		case WM_MOUSEWHEEL: io.AddMouseWheelEvent(0.0f, static_cast<float>(static_cast<int16_t>(e.wParam >> 16)) / 120.0f); break;
		case WM_KEYDOWN:
		case WM_SYSKEYDOWN:
		case WM_KEYUP:
		case WM_SYSKEYUP:
			if (const ImGuiKey key = KeyOf(e.wParam); key != ImGuiKey_None)
				io.AddKeyEvent(key, e.message == WM_KEYDOWN || e.message == WM_SYSKEYDOWN);
			break;
		case WM_CHAR:
			if (e.wParam >= 32u && e.wParam < 0x10000u)
				io.AddInputCharacterUTF16(static_cast<ImWchar16>(e.wParam));
			break;
		default: break;
		}
	}
}

// The tab beside the open one, with a gamepad's LB and RB. Which there are is only known to the bar itself, from its last frame
static void NextTab() noexcept
{
	const int by = (ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) ? 1 : 0) - (ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false) ? 1 : 0);
	ImGuiTabBar* const bar = by != 0 ? ImGui::GetCurrentContext()->CurrentTabBar : nullptr;
	if (!bar || bar->Tabs.Size < 2)
		return;
	for (int i = 0; i < bar->Tabs.Size; ++i)
		if (bar->Tabs[i].ID == bar->SelectedTabId)
			return ImGui::TabBarQueueFocus(bar, &bar->Tabs[(i + by + bar->Tabs.Size) % bar->Tabs.Size]);
}

// The standalone's own settings
void Menu::Own(const Block& block, HostSettings& s, bool& on, const MenuNews& news) noexcept
{
	const float game = block.gameMs.load(std::memory_order_relaxed), shown = block.shownMs.load(std::memory_order_relaxed);
	ImGui::Text("Game %.0f FPS, shown %.0f FPS", game > 0.0f ? 1000.0f / game : 0.0f, shown > 0.0f ? 1000.0f / shown : 0.0f);
	ImGui::Text("Picture ready after %.1f ms, unevenness %.1f %%", block.gpuMs.load(std::memory_order_relaxed), block.unevenPercent.load(std::memory_order_relaxed));
	ImGui::TextDisabled("%llu frames shown, %llu generated, %llu of the game's skipped", static_cast<unsigned long long>(block.shown.load()),
		static_cast<unsigned long long>(block.generated.load()), static_cast<unsigned long long>(block.skipped.load()));
	if (news.repeated != 0u)
		ImGui::TextDisabled("%llu pictures were the one before once more and left out", static_cast<unsigned long long>(news.repeated));
	if (news.tooMuch)
		ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.2f, 1.0f), "The graphics card can't make the frames in time. Fewer frames, lower settings or a limit\nto the game's frame rate make room");

	LanguageRow();

	ImGui::SeparatorText("Everything at once, in the other tab too");
	PresetButtons();

	ImGui::SeparatorText("Frame generation");
	ImGui::Checkbox("Generated frames", &on);
	int madeBy = static_cast<int>(s.madeBy);
	if (ImGui::Combo("Made by", &madeBy, "XeFG\0Frayxel\0"))
		s.madeBy = static_cast<MadeBy>(madeBy);
	Tip("XeFG: Intel's network, with the most quality.\n"
		"Frayxel: a search for the motion in the pictures and a blend, without a network. It runs on every graphics card and needs no\n"
		"libxess_fg.dll. Things that move in front of others have rougher edges. It also takes over where XeFG can't run.");
	ImGui::Checkbox("V Motion", &s.vMotion);
	Tip("How the motion between two of the game's pictures is found, for XeFG's frames and for Frayxel's. It puts together what the searches of Optical F5Low,\n"
		"Frayxel, Laminar and AeonSR each do best: fewer wrong places at edges, behind things that move and where the view turns, and it takes less time.\n"
		"Without it Optical F5Low does it for XeFG, and Frayxel for its own frames. A game's own motion vectors go before both.\n"
		"Measured on drawn scenes on a processor, not on a graphics card yet. Turn it off and on in a game to compare.");
	if (s.madeBy == MadeBy::Frayxel || news.standsIn)
	{
		int pairs = static_cast<int>(s.frayxelPairs);
		if (ImGui::Combo("Two frames at once", &pairs, "Never\0But not the first one\0Always\0"))
			s.frayxelPairs = static_cast<uint32_t>(pairs);
		Tip("Frayxel makes two frames that lie opposite each other, as a quarter of the way and three quarters, in one go. It takes the graphics card\n"
			"less time than one after the other, and the picture stays the same. The first frame is what everything waits for, and is ready a little later\n"
			"when it is made together with another one: that is only done with \"Always\", from 3x on. Without it, from 5x on.");
	}
	if (news.standsIn)
		ImGui::TextColored(ImVec4(1.0f, 0.65f, 0.2f, 1.0f), "XeFG can't run here, so Frayxel makes the frames. The log says why");
	enum { Multiple, Automatic, Display, Rate };
	int mode = s.targetFps == 1u ? Display : s.targetFps != 0u ? Rate : s.multiplier == 0u ? Automatic : Multiple;
	const int multiplier = static_cast<int>(s.multiplier == 0u ? (std::max)(block.multiplier.load(std::memory_order_relaxed), 2u) : s.multiplier);
	if (ImGui::Combo("How many", &mode, "A multiple of the game's\0A multiple, picked by itself\0As many as the display shows\0A number a second\0"))
	{
		s.targetFps = mode == Display ? 1u : mode == Rate ? 120u : 0u;
		if (mode == Automatic || mode == Multiple)
			s.multiplier = mode == Automatic ? 0u : static_cast<uint32_t>(multiplier);
	}
	Tip("A multiple: so many frames for each picture of the game. Every second to sixth frame is the game's own.\n"
		"Picked by itself: 2x to 4x, as many as the display can show, and fewer when the graphics card can't make them in time.\n"
		"As many as the display shows, or a number: evenly at that rate, whatever the game manages, for example 144 from a game between 50 and 70. Up\n"
		"to five for a picture. It costs a little more latency, and most frames are generated ones unless the rate is a multiple of the game's.");
	if (mode == Multiple)
	{
		int own = multiplier;
		if (ImGui::SliderInt("Multiplier", &own, 2, static_cast<int>(kMaxMultiplier), "%dx", ImGuiSliderFlags_AlwaysClamp))
			s.multiplier = static_cast<uint32_t>(own);
	}
	else if (mode == Rate)
	{
		int rate = static_cast<int>(s.targetFps);
		if (ImGui::SliderInt("Frames a second", &rate, 30, 480, "%d", ImGuiSliderFlags_AlwaysClamp))
			s.targetFps = static_cast<uint32_t>(rate);
	}
	if (s.targetFps != 0u && news.evenSteps)
		ImGui::TextDisabled("Not possible here: %s. The multiplier is picked by itself instead", news.evenSteps);
	if (s.targetFps != 0u && news.byItself)
		ImGui::TextDisabled("The game reaches this rate by itself, so no frames are made");
	int least = static_cast<int>(s.leastFps);
	if (ImGui::SliderInt("No frames under", &least, 0, 30, least == 0 ? "never" : "%d pictures a second", ImGuiSliderFlags_AlwaysClamp))
		s.leastFps = static_cast<uint32_t>(least);
	Tip("A game that shows so few pictures moves too far from one to the next for a frame between them. It is shown as it is then.");
	ImGui::Checkbox("Leave out repeated pictures", &s.skipRepeats);
	Tip("Some games show every picture twice, for example when they are held to 30. Frames between two pictures that are the same stand still, and the\n"
		"next ones jump. This finds such pictures and makes the frames between those that differ.");
	ImGui::Checkbox("Fill in the frames' edges", &s.mendEdges);
	Tip("What comes into the view when it turns is only in the newer of two pictures, and what leaves it only in the older one, so the edges of the frames\n"
		"between them flicker. This takes them from the picture that has them. Best where the game's motion vectors are read.");
	ImGui::Checkbox("Keep to what the display can show", &s.limitToDisplay);
	const bool outside = (block.request.flags & kRequestOutside) != 0u;
	Tip(outside ? "The game can't be slowed down from outside. When it shows much more than the display has room for, only every second or third picture is\n"
		"taken. A limit in the game to half the display's rate, for 2x, is better." :
		"Slows the game down a little so that the display shows every frame. Without it, frames over the refresh rate are lost and the\n"
		"motion is uneven.");
	ImGui::BeginDisabled(outside);
	ImGui::Checkbox("Even out the game's pictures", &s.evenPictures);
	Tip("Some games need short and long for a picture in turn, for example with a shadow drawn in every second one, and then move unevenly although the\n"
		"frames come evenly. The short ones are held back a little, which costs up to two in a hundred pictures. Other games aren't touched. Not from\n"
		"outside the game.");
	ImGui::Checkbox("Give a full graphics card some room", &s.easeOff);
	Tip("When the graphics card works all the time, a picture that takes it longer comes late, and the game stutters. When both happen, the game is slowed\n"
		"down by 5 in 100, up to three times, until it runs smoothly, and gets them back bit by bit. A full card alone changes nothing. If it doesn't help,\n"
		"the game is left alone. Not from outside the game.");
	if (s.easeOff && news.easedTo > 0.0f)
		ImGui::TextDisabled("Held to %.0f pictures a second", static_cast<double>(news.easedTo));
	ImGui::Checkbox("Slow the game down before a picture, not after it", &s.limitAtStart);
	Tip("A game that is slowed down for the display or for some room waits with a picture that is finished, and what you did waits in it. With this it\n"
		"begins each picture later instead, so late that it is only just finished in time: less delay for the same frames a second. A picture that\n"
		"takes much longer than the others is seen a little more. Does nothing for a game that isn't slowed down. Not from outside the game.");
	ImGui::Checkbox("Keep the game from working ahead", &s.lowLatency);
	Tip("Where the graphics card is what holds the game up, its pictures wait for it, and with them what you did. The game goes on to its next picture\n"
		"later then. Less delay, and hardly any frames a second for it. Games with Reflex, Anti-Lag 2 or XeLL do better with those. Not from outside\n"
		"the game.");
	ImGui::Checkbox("One more picture on its way while the game is held back", &s.oneMore);
	Tip("Some games begin a picture only when the display has taken the one before. While they're held back, for the display or to keep them from working\n"
		"ahead, that wait comes on top, and the game gets slower and uneven. With this such a game may have a second picture on its way, where that helps,\n"
		"and has its own number back as soon as it isn't held any more. Other games aren't touched. DirectX 10 to 12 and Vulkan, not from outside the game.");
	if (const uint32_t waits = block.gameWaits.load(std::memory_order_relaxed); waits != kWaitsNot)
		ImGui::TextDisabled(waits == kWaitsOneMore ? "This game waits for its pictures, and may have one more on its way now" : "This game waits for its pictures, and has its own number on their way");
	ImGui::EndDisabled();
	if (news.radeon)
	{
		ImGui::Checkbox("Tell Radeon Anti-Lag about the frames (Experimental)", &s.antiLagNotice);
		Tip("For when Anti-Lag is on in AMD's software and the picture stops again and again at four frames for a picture and more: the driver then waits for\n"
			"the wrong frame. Changes nothing else. No Radeon has run it yet.");
	}
	ImGui::Checkbox("Show the frames at the game's own pace (experimental)", &s.paceByGame);
	Tip("Usually the frames come at an even beat. With this each one comes as long after the moment of the game's time that it shows as every other one.\n"
		"Where the game's pictures take long and short in turn the motion is more even then, though the frames aren't. In games that even out their own\n"
		"time, or whose pictures are begun long before, it can be the other way round: look at a slow turn of the camera with and without it. Not for a\n"
		"steady rate. On made-up games the motion was off by a fifth to a tenth of what it is without, and the latency the same.");
	ImGui::BeginDisabled(s.warp);
	ImGui::Checkbox("Get every frame ready before its moment", &s.copyAhead);
	Tip("A frame is copied into the display's buffer a little early, and only handed over at its moment, so that the time the copy takes doesn't move it.\n"
		"Turn it off if the frames come less evenly with it. Not together with Frame Warp.");
	ImGui::EndDisabled();
	ImGui::Checkbox("V-Sync", &s.vsync);
	Tip("No tearing without a variable refresh rate, for more latency.");
	int framesOn = static_cast<int>(s.framesOn);
	if (ImGui::Combo("Graphics card for the frames (Experimental)", &framesOn, "the game's\0the one the display is connected to\0another one\0"))
		s.framesOn = static_cast<uint32_t>(framesOn);
	Tip("For a computer with two graphics cards: the second one makes the frames and shows them, and the first has all of its time for the game. Every picture\n"
		"goes through the computer's memory once, so it is seen some milliseconds later. Connect the display to the card that makes the frames, or Windows\n"
		"has to bring every one of them back. Takes effect when the game starts the next time. Nobody has run it on two cards yet.");
	if (news.twoCards)
		ImGui::TextDisabled("The frames are made on another card than the game's. A picture gets out of the game's in %.1f ms", static_cast<double>(news.acrossMs));
	const bool canHaveScene = !outside && (block.api == Api::D3D11 || block.api == Api::D3D12 || block.api == Api::Vulkan);
	ImGui::BeginDisabled(!canHaveScene);
	ImGui::Checkbox("The game's own depth and motion", &s.sceneData);
	Tip("Looks for the depth, the motion vectors and the camera that the game draws with, instead of estimating the motion from the picture alone.\n"
		"Cleaner edges and less work for the graphics card where it finds them. Unity, Unreal and most other engines, and games that call an\n"
		"upscaler. Direct3D 11, 12 and Vulkan, and older games on DXVK.\n\n"
		"Takes effect when the game starts the next time. It hooks the game's drawing: turn it off if the game crashes or draws something wrong.");
	ImGui::BeginDisabled(!s.sceneData);
	ImGui::Checkbox("Search for what moves by itself", &s.findMovers);
	Tip("For a game that has depth and a camera, but no motion vectors. The camera says how everything that stands still moves on the screen; people,\n"
		"cars and other things that move by themselves are searched for in the two pictures. By MFG-Unlocker. Off: the optical flow finds them.");
	ImGui::Checkbox("Check the game's motion vectors (experimental)", &s.twoMotions);
	Tip("A game's motion vectors leave out shadows, smoke, what is seen through glass, and things that only its shaders move. Those are dragged along with what is\n"
		"behind them in the frames. With this the motion is looked for in the pictures as well, and each place goes by the one of the two that fits them. Frayxel, which\n"
		"always looks for it, gets the game's vectors beside its own: cleaner edges.\n\n"
		"Performance: one more search for each of the game's pictures with XeFG, next to nothing with Frayxel. Not measured on a graphics card yet.");
	ImGui::EndDisabled();
	ImGui::EndDisabled();
	const bool intoPicture = canHaveScene && block.api != Api::Vulkan; // nothing goes back into the game's picture there
	const bool byItself = block.api == Api::D3D8 || block.api == Api::D3D9 || block.api == Api::D3D10 || block.api == Api::OpenGL; // the front finds it without the scene feed
	ImGui::BeginDisabled(!canHaveScene && (outside || !byItself));
	ImGui::Checkbox("Leave the game's interface out of the frames", &s.findInterface);
	Tip("Looks for the picture as it is before the game draws its interface over it, so that the interface stands still in the frames that are made\n"
		"between the game's, instead of being drawn along with what moves behind it. For games that draw it over the finished picture, or into a\n"
		"picture of its own that the last step lays over the scene. It goes on when the two pictures only differ in some places that\n"
		"stay where they are. In Vulkan games only where the game draws its interface in a render pass of its own. Needs the depth and motion above, or super resolution, but not in Direct3D 9 and 10 and\n"
		"in OpenGL, where a change takes effect when the game starts the next time. Turn it off if things flicker or an outline is left behind.");
	ImGui::EndDisabled();
	ImGui::BeginDisabled(!intoPicture);
	int super = static_cast<int>(s.superResolution);
	if (ImGui::Combo("Super resolution", &super, "Off\0DittoSR\0XeSS\0FSR\0DLSS\0"))
		s.superResolution = static_cast<uint32_t>(super);
	Tip("For games that have none: the game draws fewer pixels, or as many with the smoother edges, and this makes the whole picture out of them and of\n"
		"the ones before. It needs the game's own depth and motion vectors, and is there once they are found. Unity, Unreal, FromSoftware's and some\n"
		"other engines take another size by themselves; in the others it only smooths the edges.\n\n"
		"DittoSR is part of this. XeSS, FSR and DLSS need their dlls in the folder XeMFG-SR beside the standalone (see docs/STANDALONE.md). DLSS is\n"
		"for RTX graphics cards; on a Radeon RX 9000 OpenSR runs it from there, and others need a replacement of NVIDIA's NGX.\n\n"
		"A change counts when this menu is closed. If neither this nor the depth and motion above was on when the game started, it takes the next\n"
		"start.");
	if (s.superResolution != 0u)
	{
		int superMode = static_cast<int>(s.superMode);
		if (ImGui::Combo("The game draws", &superMode, "All pixels (anti-aliasing)\0Two thirds each way (quality)\0A little over half each way (balanced)\0Half each way (performance)\0"
			"A third each way (ultra performance)\0"))
			s.superMode = static_cast<uint32_t>(superMode);
		bool instead = !s.gameTaa;
		if (ImGui::Checkbox("In place of the game's own anti-aliasing (TAA)", &instead))
			s.gameTaa = !instead;
		Tip("Leave the game's temporal anti-aliasing on in its settings. Its pass is looked for and left out, and super resolution does its work at that\n"
			"point of the picture: sharper, less smearing, and the interface isn't touched. Until the pass is found, or where it isn't, the game's stays.\n"
			"Unity and Unreal, and a few games that are known by their shaders (docs/STANDALONE.md). Turn it off if things in motion shake.");
		ImGui::SliderInt("Sharpen what it makes", &s.srSharpness, 0, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
		Tip("FSR 1's sharpening (RCAS) over the picture that super resolution makes. 0: none. XeSS and FSR 2 to 4 are a little soft, DLSS seldom needs it.\n"
			"The other slider, Sharpness, is for a picture that is scaled up to the window.");
		ImGui::Checkbox("Less of a trail behind what moves fast", &s.srTrails);
		Tip("What a thing in front has just uncovered starts anew instead of keeping some of its color, and next to where something quick was the picture stays\n"
			"within the colors that the game draws there now. Off: as the upscaler makes it. Turn it off if places behind moving things get rough.");
		ImGui::SliderInt("Fewer blinking dots", &s.srSteady, 0, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
		Tip("Evens out the pattern of every other pixel that shadows and reflections at half the size leave, and mixes the picture with the one before along\n"
			"the motion. 0: none. Fine things in motion get a little softer with it.");
		ImGui::BeginDisabled(s.superMode == 0u);
		ImGui::Checkbox("Sharper textures", &s.sharperTextures);
		Tip("A game that draws fewer pixels takes smaller versions of its textures. This has it take those for the whole size, as an engine with an upscaler\n"
			"of its own does. For textures that repeat, on top of what the game sets. Not in Unreal, which does it itself.");
		ImGui::EndDisabled();
		ImGui::Checkbox("Light from surface to surface (SSRTGI, experimental)", &s.light.on);
		Tip("A lit red wall makes the floor beside it red, and corners get darker. For games that have no ray tracing. It is found in the picture and its\n"
			"depth, before super resolution, so only what is on the screen gives light, and no graphics card needs ray tracing for it. It costs the graphics\n"
			"card time for every pixel the game draws. Fog and glass get the light of what is behind them.");
		if (s.light.on)
		{
			ImGui::SliderInt("Light", &s.light.light, 0, 200, "%d %%", ImGuiSliderFlags_AlwaysClamp);
			ImGui::SliderInt("Shade", &s.light.shade, 0, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
			Tip("How dark corners get. The game may have some of its own: ambient occlusion in its settings. Turn that off or this down if it's too much.");
			ImGui::SliderInt("How far it looks", &s.light.reach, 5, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
			Tip("In parts of the picture's height.");
			ImGui::SliderInt("Less of it in the distance", &s.light.away, 0, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
			Tip("For fog, which gets the light of what is behind it: the more, the nearer it ends, reflections too. 0 %: it is the same everywhere.");
			ImGui::SliderInt("Most light that a surface gets", &s.light.most, 0, 10, s.light.most == 0 ? "whatever comes" : "%d x its own", ImGuiSliderFlags_AlwaysClamp);
			Tip("In times of its own color. For dark things that look veiled beside something bright.");
			ImGui::Checkbox("No shade on what is bright", &s.light.bright);
			Tip("Lamps, and what the sun shines on.");
		}
		ImGui::Checkbox("Reflections on level ground (SSR, experimental)", &s.light.mirrors);
		Tip("Floors, streets and still water mirror what stands on them, as if they were wet. A game doesn't say how smooth its surfaces are, so whatever is\n"
			"flat and faces up does it. Only what is on the screen is mirrored. Turn it off where the ground is meant to be dry.");
		if (s.light.mirrors)
		{
			ImGui::SliderInt("How strong", &s.light.strength, 0, 200, "%d %%", ImGuiSliderFlags_AlwaysClamp);
			Tip("100 %: as much as water does, which is little from above and a lot far away.");
			ImGui::SliderInt("How blurred", &s.light.blur, 0, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
		}
		if (s.light.Any())
		{
			ImGui::Combo("How much it looks", &s.light.quality, "Little (fast)\0Usual\0Much (slow)\0");
			ImGui::SliderInt("Relief", &s.light.relief, 0, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
			Tip("Joints between bricks, grain and folds, which the depth doesn't have: light and reflections go by them, too. It is guessed from the picture, where\n"
				"darker counts as deeper, so painted patterns get a little of it as well. 0 %: off.");
			ImGui::Checkbox("The game's own relief (Unreal Engine)", &s.light.own);
			Tip("An Unreal game draws which way its surfaces face, with their relief, and how rough they are. Where that is found and agrees with the depth, it goes\n"
				"before what is guessed, and reflections are on whatever is smooth, walls too, instead of on all level ground. After a restart of the game.");
			ImGui::Combo("Show", &s.light.show, "The picture\0Only the shade\0Only the light\0Only the reflections\0Which way everything faces\0");
		}
	}
	if (s.superResolution == 3u)
	{
		int shaders = static_cast<int>(s.fsrShaders);
		if (ImGui::Combo("FSR's shaders", &shaders, "AMD's\0Exact (FSR 4 for RX 6000 and RX 7000)\0Lossy (FSR 4 for RX 6000 and RX 7000)\0"))
			s.fsrShaders = static_cast<uint32_t>(shaders);
		Tip("AMD's dll has FSR 4 for the RX 9000 and FSR 3.1 for the others. fsr4-shader-performance-overrides has FSR 4 with rewritten, quicker shaders for the\n"
			"older ones. The package has it for all of them; else put the folders exact and lossy of its archive for your card into XeMFG-SR. Exact makes AMD's own\n"
			"picture. Lossy is quicker and a little softer, and what gets brighter follows a few frames late. Leave it at AMD's with an RX 9000.\n"
			"On an Intel card with matrix units (Arc A and B, 130T, 140V and the like) the one in XeMFG-SR\\arc goes before them.\n\n"
			"These are changed files: only for games without anti-cheat.\n\n"
			"Performance: not measured here. Its author says 3.14 ms for exact in place of 4.83 ms (RX 7800 XT, 3840x2160).");
	}
	if (s.superResolution == 4u)
	{
		int preset = 0;
		for (int i = 0; i < static_cast<int>(std::size(kDlssPresets)); ++i)
			if (kDlssPresets[i].number == s.dlssPreset)
				preset = i;
		const auto name = [](void*, int i) { return kDlssPresets[i].name; };
		if (ImGui::Combo("DLSS preset", &preset, name, nullptr, static_cast<int>(std::size(kDlssPresets))))
			s.dlssPreset = kDlssPresets[preset].number;
		Tip("Which of the networks in nvngx_dlss.dll. E is the older and quicker one. J, K, L and M are transformers: steadier and sharper, and slower.\n"
			"L and M came with DLSS 4.5 and are quick on the RTX 40 and 50 only. A dll that doesn't have one takes its own choice.\n\n"
			"A, N and O are for Odd DLSS, which runs K and M with kernels of its own on the RTX 50, and on the RTX 40 as a trial. The package has it in\n"
			"XeMFG-SR\\odd-dlss, and it needs NVIDIA's nvngx_dlss.dll 310.5 or newer (Get-files.bat). Without it they are what NVIDIA's dll makes of them. Only for games without anti-cheat.\n\n"
			"Performance: not measured here. Its author says 1.4 to 1.5 times as fast for A, 1.2 for N and 1.35 for O (RTX 5060 for laptops, 1920x1200).");
	}
	ImGui::EndDisabled();
	if (canHaveScene && block.sceneText[0] != 0)
	{
		char text[sizeof(block.sceneText)]{};
		std::copy_n(block.sceneText, sizeof(text) - 1u, text); // another thread writes it
		ImGui::TextDisabled("%s", text);
	}

	ImGui::SeparatorText("Frame Warp");
	ImGui::Checkbox("Turn the frames with the mouse", &s.warp);
	Tip("Every frame, the game's own and the generated ones, is turned to where the mouse points right before it is shown. Looking around then has\n"
		"next to none of the delay of the game and of frame generation. Only turning: walking, aiming assistance and hits stay the game's.\n\n"
		"It finds out by itself how the view follows the mouse, in a few seconds of looking around. The interface and the weapon stay in place. What\n"
		"comes in at an edge is taken from the game's own pictures, and stretched a little in a quick turn. A gamepad's right stick works as well\n"
		"(XInput).");
	ImGui::BeginDisabled(!s.warp);
	ImGui::SliderInt("Strength", &s.warpStrength, 10, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
	Tip("Less leaves more of the delay and has less to stretch at the edges.");
	ImGui::SliderInt("Turned by at most", &s.warpMost, xemfg_warp::kLeastTurn, xemfg_warp::kFurthestTurn, "%d degrees", ImGuiSliderFlags_AlwaysClamp);
	Tip("In a quick turn a frame would have to be turned further than there is picture for. More follows the hand closer then, and shows more of the\n"
		"edge that the turn goes to stretched, as the game hasn't drawn that yet. 15 is the usual one. Slow turns are the same with every one.");
	{
		constexpr auto& limits = xemfg_warp::kNearLimits;
		const auto name = [](void*, int i) -> const char* {
			static char text[limits.size()][12];
			std::snprintf(text[i], sizeof(text[i]), i == 0 ? "Off" : "%g", limits[static_cast<size_t>(i)] / 100.0);
			return text[i];
		};
		int at = static_cast<int>(std::lower_bound(limits.begin(), limits.end() - 1, s.warpNear) - limits.begin());
		ImGui::BeginDisabled(!s.sceneData);
		if (ImGui::Combo("What is nearer stays still", &at, name, nullptr, static_cast<int>(limits.size())))
			s.warpNear = limits[static_cast<size_t>(at)];
		ImGui::EndDisabled();
		Tip("For a weapon or hands that come along when the view turns, as they sway: by itself it sees only what stands still on the screen. It needs\n"
			"the game's own depth (above). It is in meters if the game's picture begins 0.1 m away, as many do: start with 0.75, and take less or more\n"
			"until the weapon stays and the scene turns. A wall that is as near stays still as well.");
	}
	ImGui::Checkbox("Read the mouse as late as possible (experimental)", &s.warpLate);
	Tip("A frame may wait for the graphics card after its turn was worked out. With this the turn is kept new until the graphics card gets to the\n"
		"frame, which then takes the newest one. It gains what the frame would have waited: with \"Measurements\" on the screen, the line \"turned ... ms\n"
		"after the mouse was read\" says how long that is. Under half a millisecond there is nothing to gain.");
	ImGui::EndDisabled();
	if (s.warp && news.warp && *news.warp)
		ImGui::TextDisabled("%s", news.warp);

	ImGui::SeparatorText("Measurements");
	ImGui::Checkbox("On the screen", &s.measure);
	Tip("How long the processor and the call that shows a picture take, when the graphics card is through with it, how evenly the frames come, and how long it\n"
		"takes from the game's start of a picture, or from a mouse click, to the display.");
	ImGui::SameLine();
	ImGui::Checkbox("Into a file", &s.measureFile);
	Tip("Every frame with PresentMon's columns, beside XeMFG-Standalone.ini. What only Windows knows says NA there. A PresentMon that runs at the same time\n"
		"(--track_frame_type) is told which frames are generated.");
	if (news.file && *news.file)
	{
		ImGui::SameLine();
		ImGui::TextDisabled("%s", news.file);
	}
	if (ImGui::Button(news.testing ? "Stop the latency test" : "Test the latency"))
		wantsLatency = true;
	Tip("Moves the mouse to and fro a few times after this menu is closed, and measures how long it takes until the view turns. In a game that is looked\n"
		"around in with the mouse, at a place where nothing happens. Let go of the mouse meanwhile.");
	ImGui::SameLine();
	if (ImGui::Button(news.recording ? "Stop the test" : "Record a test"))
		wantsTest = true;
	Tip("Two minutes for a report. After this menu is closed the game is shown without generated frames, at 2x, 3x and 4x, and the same back again. Stay in\n"
		"one place and look around slowly, or walk the same way over and over: a picture that stands still gets no frames. What was measured goes into one file beside XeMFG-Standalone.ini, XeMFG-Test-<date>.zip, with\n"
		"every frame's times, the logs and the settings. Your name and your computer's aren't in it. Nothing is sent: that is up to you.");

	ImGui::SeparatorText("This menu");
	ImGui::Checkbox("Both sticks of the gamepad open it", &s.menuPad);
	Tip("Pressed down together for a second, they open and close this menu. Once it is open a gamepad always works in it: the arrows or the left stick, A to take,\n"
		"B to go back, LB and RB for the tabs. Meanwhile the game gets neither the keys nor the gamepad. It has to be one that Windows has as an Xbox controller.\n"
		"Off: a few games use both sticks themselves.");

	ImGui::SeparatorText("Picture");
	ImGui::Checkbox("Upscale", &s.upscale);
	Tip("When the game draws fewer pixels than its window has: pick a lower resolution in the game, this fills the window.");
	ImGui::BeginDisabled(!s.upscale);
	int scaler = static_cast<int>(s.scaler);
	if (ImGui::Combo("Upscaler", &scaler, "FSR 1\0MAKO\0"))
		s.scaler = scaler == 1 ? Scaler::Mako : Scaler::Fsr1;
	Tip("FSR 1: cleaner edges. MAKO: crisper and cheaper, one pass. In HDR with half floats it is always MAKO.");
	ImGui::SliderInt("Sharpness", &s.sharpness, 0, 100, "%d %%", ImGuiSliderFlags_AlwaysClamp);
	ImGui::EndDisabled();
}

bool Menu::Draw(ID3D12Device* device, ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list, D3D12_CPU_DESCRIPTOR_HANDLE target, DXGI_FORMAT format,
	uint32_t width, uint32_t height, MenuColors colors, const Block& block, HostSettings& settings, bool& on, const MenuNews& news) noexcept
{
	if (failed)
		return false;
	try
	{
		const bool fresh = !context;
		if (!Start(device, queue, format))
		{
			failed = true;
			return false;
		}
		if (fresh)
			taken = block.inputs.load(std::memory_order_acquire);
		ImGui::SetCurrentContext(context);
		ImGuiIO& io = ImGui::GetIO();
		io.DisplaySize = ImVec2(static_cast<float>(width), static_cast<float>(height));
		LARGE_INTEGER now{}, second{};
		QueryPerformanceCounter(&now);
		QueryPerformanceFrequency(&second);
		io.DeltaTime = last ? std::clamp(static_cast<float>(static_cast<double>(now.QuadPart - last) / static_cast<double>(second.QuadPart)), 0.0001f, 0.25f) : 0.016f;
		last = now.QuadPart;
		ImGui::GetStyle().FontScaleMain = std::clamp(static_cast<float>(height) / 1080.0f, 0.75f, 3.0f);
		Feed(block, width, height);
		if (news.pad && news.open)
			news.pad->Feed(io);
		if (fontFor != menu_language::Chosen())
		{
			fontFor = menu_language::Chosen();
			FontFor(*fontFor);
		}

		ImGui_ImplDX12_NewFrame();
		ImGui::NewFrame();
		const float scale = ImGui::GetStyle().FontScaleMain;
		io.MouseDrawCursor = news.open; // the game's may be hidden
		if (news.notice)
		{
			ImGui::SetNextWindowPos(ImVec2(static_cast<float>(width) * 0.5f, 24.0f * scale), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
			ImGui::SetNextWindowBgAlpha(0.75f);
			if (ImGui::Begin("notice", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
					ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings))
			{
				ImGui::PushTextWrapPos((std::min)(static_cast<float>(width) * 0.8f, 900.0f * scale));
				ImGui::TextUnformatted(news.notice);
				ImGui::PopTextWrapPos();
			}
			ImGui::End();
		}
		// In the corner that games leave free most
		if (news.table || news.latency)
		{
			ImGui::SetNextWindowPos(ImVec2(static_cast<float>(width) - 16.0f * scale, 16.0f * scale), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
			ImGui::SetNextWindowBgAlpha(0.6f);
			if (ImGui::Begin("measurements", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
					ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings))
			{
				ImGui::PushTextWrapPos((std::min)(static_cast<float>(width) * 0.8f, 620.0f * scale));
				if (news.table)
					ImGui::TextUnformatted(news.table);
				if (news.table && news.latency)
					ImGui::Separator();
				if (news.latency)
					ImGui::TextUnformatted(news.latency);
				ImGui::PopTextWrapPos();
			}
			ImGui::End();
		}
		if (news.open)
		{
			ImGui::SetNextWindowSize(ImVec2(720.0f * scale, 640.0f * scale), ImGuiCond_FirstUseEver);
			ImGui::SetNextWindowPos(ImVec2(60.0f * scale, 60.0f * scale), ImGuiCond_FirstUseEver);
			if (ImGui::Begin("XeMFG standalone", nullptr, ImGuiWindowFlags_NoCollapse) && ImGui::BeginTabBar("tabs"))
			{
				gPressed = &settings;
				xefg_perf::gPressHere = PressHere;
				NextTab();
				if (ImGui::BeginTabItem("Standalone"))
				{
					Own(block, settings, on, news);
					ImGui::EndTabItem();
				}
				DrawPluginTabs();
				gPressed = nullptr;
				ImGui::EndTabBar();
			}
			ImGui::End();
		}
		ImGui::Render();
		if (colors != MenuColors::Srgb)
			Convert(ImGui::GetDrawData(), colors);
		list->OMSetRenderTargets(1, &target, FALSE, nullptr);
		ID3D12DescriptorHeap* heaps[] = { heap.Get() };
		list->SetDescriptorHeaps(1, heaps);
		ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), list);
		return true;
	}
	catch (...)
	{
		failed = true;
		return false;
	}
}

} // namespace xemfg_standalone
