// SPDX-License-Identifier: GPL-3.0-or-later
//
// The menus' languages (src/MenuLanguage.h, TranslatedApi.h and standalone/MenuWords.h) without a game or a graphics card: what a file says, what is
// looked up how, the letters of a font, and Dear ImGui's widgets through it.
// Usage: menu_language_test <the folder languages> [a font with every Vietnamese letter] [a font without]

#include "../../src/TranslatedApi.h"
#include "../../src/standalone/MenuWords.h"

#include <cstdio>

namespace
{
using namespace menu_language;
int gFailed = 0;

void Check(const char* what, bool ok, const std::string& got = {})
{
	std::printf("%s  %s%s%s\n", ok ? "ok    " : "FAILED", what, ok || got.empty() ? "" : ": ", ok ? "" : got.c_str());
	gFailed += ok ? 0 : 1;
}
void Same(const char* what, const std::string& got, const std::string& want) { Check(what, got == want, "\"" + got + "\" instead of \"" + want + "\""); }

constexpr const char* kFile = "# a comment\r\n"
	"msgid \"\"\r\nmsgstr \"\"\r\n\"Language: xx\\n\"\r\n\"X-Menu-Name: Ti\xE1\xBA\xBFng\\n\"\r\n\r\n"
	"msgid \"Light\"\nmsgstr \"S\xC3\xA1ng\"\n\n"
	"msgid \"Untranslated\"\nmsgstr \"\"\n\n"
	"#, fuzzy\nmsgid \"Unsure\"\nmsgstr \"no\"\n\n"
	"msgid \"\"\n\"A description that the code\\n\"\n\"breaks in two lines.\"\nmsgstr \"One \\\"line\\\"\"\n\n"
	"msgid \"Performance: not measured\"\nmsgstr \"P\"\n\n"
	"msgid \"off: {}\"\nmsgstr \"T: {}\"\n\n"
	"msgid \"off: {} of {} frames\"\nmsgstr \"{1} F, {0} T\"\n\n"
	"msgid \"Generating {}x (cap, {}x)\"\nmsgstr \"only one {}\"\n\n"
	"#, c-format\nmsgid \"%d degrees\"\nmsgstr \"%d \xC4\x91\xE1\xBB\x99\"\n\n"
	"#, c-format\nmsgid \"%d pictures\"\nmsgstr \"%s\"\n\n"
	"#~ msgid \"Gone\"\n#~ msgstr \"x\"\n";

std::string gShown;
std::vector<std::string> gItems;

OptiPluginApi OldApi()
{
	OptiPluginApi a{};
	a.size = offsetof(OptiPluginApi, SaveSettings); // as an OptiScaler that has less
	a.Text = [](const char* text) { gShown = text; };
	a.Checkbox = [](const char* label, bool* value) { gShown = label; return *value; };
	a.SliderInt = [](const char* label, int32_t*, int32_t, int32_t, const char* format) { gShown = std::string(label) + "|" + (format ? format : "null"); return false; };
	a.Combo = [](const char* label, int32_t*, const char* const* items, int32_t count, const bool*) {
		gShown = label;
		gItems.assign(items, items + count);
		return true;
	};
	return a;
}
} // namespace

int main(int argc, char** argv)
{
	if (argc < 2)
		return 2;

	Catalog c = Parse(kFile);
	Same("what the language calls itself", c.name, "Ti\xE1\xBA\xBFng");
	Same("a line", Translate(c, "Light"), "S\xC3\xA1ng");
	Same("one that isn't translated", Translate(c, "Untranslated"), "Untranslated");
	Same("one that is marked as unsure", Translate(c, "Unsure"), "Unsure");
	Same("one that isn't there", Translate(c, "Something new"), "Something new");
	Same("one that is gone", Translate(c, "Gone"), "Gone");
	Same("the space around it stays", Translate(c, " Light "), " S\xC3\xA1ng ");
	Same("other line breaks than in the file", Translate(c, "A description that\nthe code breaks\nin two lines."), "One \"line\"");
	Same("a line that the code adds", Translate(c, "A description that the code\nbreaks in two lines.\nPerformance: not measured."), "One \"line\"\nP.");
	Same("paragraphs", Translate(c, "Light\n\nNew\n\nLight"), "S\xC3\xA1ng\n\nNew\n\nS\xC3\xA1ng");
	Same("a name in it", Translate(c, "off: Light"), "T: S\xC3\xA1ng");
	Same("the one that says more goes first, in another order", Translate(c, "off: 3 of 17 frames"), "17 F, 3 T");
	Same("a translation that lacks a number isn't used", Translate(c, "Generating 3x (cap, 4x)"), "Generating 3x (cap, 4x)");
	Same("numbers alone", Translate(c, "12.5 %"), "12.5 %");
	Same("nothing", Translate(c, ""), "");
	Same("long lines are broken", Wrapped("aa bb cc\ndd ee", 5u), "aa bb\ncc\ndd ee");
	Same("letters count, not bytes", Wrapped("\xE1\xBB\x99\xE1\xBB\x99 b", 4u), "\xE1\xBB\x99\xE1\xBB\x99 b");
	Check("files that are no such files", Parse("").words.empty() && Parse("msgid").words.empty() && Parse("msgid \"a\nmsgstr \"b").words.empty() && Parse("\"\\").words.empty());

	// A font without the letters with two marks, as OptiScaler's
	bool changed = false;
	Catalog plain = c;
	Check("OptiScaler's font shows it with fewer marks", FitTo(plain, LettersOfHack(), changed) && changed);
	Same("a mark less", *Exact(plain, "%d degrees"), "%d \xC4\x91\xC3\xB4");
	plain = c;
	Check("a font that lacks more than that", !FitTo(plain, LettersOfImGui(), changed));
	std::string tones, without;
	for (const char32_t l : U"\u1EA0\u1EA1\u1EAD\u1EB7\u1EC7\u1ECB\u1ED9\u1EE3\u1EE5\u1EF1\u1EF9\u1EF8\u1EDA")
		if (l != 0u)
			Append(without, WithoutTone(l));
	for (const char32_t l : U"Aa\u00E2\u0103\u00EAi\u00F4\u01A1u\u01B0yY\u01A0")
		if (l != 0u)
			Append(tones, l);
	Same("the letter under each mark", without, tones);
	Check("no font", LettersOf("").empty() && LettersOf("ttcf").empty() && LettersOf(std::string(200u, '\xFF')).empty());
	if (argc > 2)
	{
		const Ranges every = LettersOfFile(argv[2]);
		Check("a font with every Vietnamese letter", !every.empty() && Has(every, 0x1ED9u) && Has(every, 0x1B0u) && Has(every, U'a') && !Has(every, 0xE000u + 0x18FFu));
	}
	if (argc > 3)
	{
		const Ranges some = LettersOfFile(argv[3]);
		Check("a font without some", !some.empty() && !Has(some, 0x1ED9u) && Has(some, U'a'));
	}

	// The files that come with the mod, with the menus' calls
	Check("the first one starts it", Start(argv[1], "nothing of the kind", LettersOfHack()));
	Check("and nobody else", !Start(argv[1], "vi", {}));
	Check("an unknown language is English", Chosen().empty() && ChosenIndex() == 0 && Words("Light") == "Light" && Label("Light##2") == "Light##2");
	Check("English goes first", Languages().size() >= 2u && Languages()[0].name == "English" && Languages()[0].code.empty());
	OptiPluginApi old = OldApi();
	const OptiPluginApi* api = Translated(&old);
	Check("no more of the API than OptiScaler has", api->size == old.size && !OPTI_API_HAS(api, SaveSettings) && !OPTI_API_HAS(api, RegisterProvider) && !api->Button && OPTI_API_HAS(api, Text));
	bool yes = true;
	int32_t one = 1;
	api->Checkbox("Sharper motion##x", &yes);
	Same("English words are as they were", gShown, "Sharper motion##x");
	for (const Language& l : Languages())
	{
		if (l.code.empty())
			continue;
		SetLetters({});
		Choose(l.code);
		std::printf("        %s: %s, %zu lines\n", l.code.c_str(), l.name.c_str(), Lines());
		Check("a language is there", Chosen() == l.code && Lines() > 0u && FontSays() == Font::Fits);
		size_t broken = 0u;
		EachEntry(ReadAll(l.file, kLargestFile), [&](const std::string& english, const std::string& own, bool unsure) {
			if (english.empty() || own.empty() || unsure)
				return;
			std::string filled = english, number = "7";
			for (size_t at; (at = filled.find("{}")) != std::string::npos; number[0] = number[0] == '7' ? '8' : '7')
				filled.replace(at, 2u, number);
			const std::string shown = Words(filled);
			// The same text as the file has is fine, a name for example
			if ((Key(shown) == Key(filled) && own != english) || shown.find("{}") != std::string::npos || shown.empty())
				++broken, std::printf("        isn't found: %s\n", english.c_str());
		});
		Check("every line of its file is found", broken == 0u, std::to_string(broken) + " aren't");
	}
	Choose("vi");
	if (Chosen() == "vi")
	{
		api->Checkbox("Sharper motion##x", &yes);
		Check("a widget's label keeps what it is told apart by", gShown.ends_with("##Sharper motion##x") && !gShown.starts_with("Sharper"), gShown);
		const char* const items[] = { "Auto", "K", "Something new" };
		api->Combo("UI alpha mode", &one, items, 3, nullptr);
		Check("a list", gItems.size() == 3u && gItems[0] != "Auto" && gItems[1] == "K" && gItems[2] == "Something new");
		api->SliderInt("A frame is turned by at most", &one, 3, 25, "%d degrees");
		Check("a slider keeps its number", gShown.find("|%d ") != std::string::npos && gShown.find("degrees") == std::string::npos, gShown);
		api->SliderInt("New", &one, 3, 25, nullptr);
		api->Text("Generating 3x");
		Check("a text with a number", gShown.find('3') != std::string::npos && gShown != "Generating 3x", gShown);
		SetLetters(LettersOfHack());
		Check("in OptiScaler's font with fewer marks", FontSays() == Font::WithoutMarks && Names().size() == Languages().size());
		SetLetters(LettersOfImGui());
		Check("in a font without its letters in English", FontSays() == Font::Lacks && Words("Light") == "Light" && Chosen() == "vi" && !Shows("vi", LettersOfImGui()));
		SetLetters({});
	}

	// Dear ImGui itself. The same widgets as the standalone menu has
	{
		::ImGui::CreateContext();
		ImGuiIO& io = ::ImGui::GetIO();
		io.IniFilename = nullptr;
		io.DisplaySize = ImVec2(800.0f, 600.0f);
		io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
		if (argc > 2)
			io.Fonts->AddFontFromFileTTF(argv[2], 18.0f);
		namespace Menu = xemfg_standalone::menu_words;
		int picked = 1, number = 5;
		for (int i = 0; i < 2; ++i)
		{
			::ImGui::NewFrame();
			::ImGui::Begin("test");
			Menu::Text("Game %.0f FPS, shown %.0f FPS", 60.0, 120.0);
			Menu::TextDisabled("%s", "100 %d %s");
			Menu::TextColored(ImVec4(1, 1, 1, 1), "%s", "Light");
			Menu::SeparatorText("Frame generation");
			Menu::Checkbox("Generated frames", &yes);
			const ImVec2 before = ::ImGui::GetItemRectSize();
			::ImGui::Checkbox("Generated frames", &yes);
			Check("the words on the screen are others", before.x != ::ImGui::GetItemRectSize().x);
			Menu::Combo("Two frames at once", &picked, "Never\0But not the first one\0Always\0");
			Menu::SliderInt("Turned by at most", &number, 3, 25, "%d degrees");
			Menu::SliderInt("How blurred", &number, 0, 100, "%d %%");
			Menu::Button("Undo");
			Menu::SetTooltip("%s", "Light");
			::ImGui::End();
			::ImGui::Render();
		}
		::ImGui::DestroyContext();
	}

	std::printf(gFailed == 0 ? "All passed\n" : "%d failed\n", gFailed);
	return gFailed == 0 ? 0 : 1;
}
