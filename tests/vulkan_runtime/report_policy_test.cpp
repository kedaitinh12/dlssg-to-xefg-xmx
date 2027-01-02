// SPDX-License-Identifier: GPL-3.0-or-later
//
// Linux unit tests for src/report/ReportPolicy.h, what the menu's "Make a report" is made of:
//   - nobody's name goes out with a log, however long it is, nor with a dump, in which nothing may move
//   - a log that is too long keeps whole lines of its beginning and its end
//   - where OptiScaler's log is by its ini, and NVIDIA's own number of a driver
// The zip itself is unpacked in tests/standalone/pacer_test.cpp

#include "report/ReportPolicy.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace
{
int gChecks = 0;
int gFailed = 0;

#define CHECK(expr) do { \
	++gChecks; \
	if (!(expr)) { \
		++gFailed; \
		std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
	} \
} while (0)

std::string Wide(std::u16string_view text)
{
	std::string out;
	for (const char16_t c : text)
	{
		out += static_cast<char>(c & 255);
		out += static_cast<char>(c >> 8);
	}
	return out;
}
} // namespace

int main()
{
	using namespace xemfg_report;
	using namespace std::string_view_literals;
	const std::vector<std::string> names = { "Mai Anh", "MAI-PC", "Vi\xE1\xBB\x87t", "An" };
	const std::vector<std::u16string> wide = { u"Mai Anh", u"MAI-PC", u"Vi\u1EC7t", u"An", u"Lan" };

	// Texts
	{
		const auto clean = [&names](const std::string& text) { return WithoutNames(text, names); };
		CHECK(clean("C:\\Users\\Mai Anh\\x, D:/users/other/y and /home/mai/z") == "C:\\Users\\player\\x, D:/users/player/y and /home/player/z");
		CHECK(clean("/home/users/mai/x") == "/home/player/player/x"); // one folder of users in another one
		CHECK(clean("{\"a\":\"C:\\\\Users\\\\mai anh\\\\b\",\"c\":\"C:\\\\Users\\\\Lan\"}") == "{\"a\":\"C:\\\\Users\\\\player\\\\b\",\"c\":\"C:\\\\Users\\\\player\"}");
		CHECK(clean("Vi\xE1\xBB\x87t on mai-pc, An plays") == "player on player, An plays"); // two letters are in half of all words
		CHECK(clean("xMai Anh, Mai Anh2, _mai-pc") == "xMai Anh, Mai Anh2, _mai-pc");
		CHECK(clean("mai-pc mai-pc\nmai-pc") == "player player\nplayer" && clean("").empty() && clean("nothing") == "nothing");

		// OptiScaler's log has a path in every other line, and the game goes on meanwhile
		std::string lines;
		while (lines.size() < 6u << 20u)
			lines += "[12:00:00.123456] [T] LoadLibraryExW: C:\\Users\\Mai Anh\\Games\\bin\\x64\\some.dll for mai-pc\n";
		const auto before = std::chrono::steady_clock::now();
		const std::string cleaned = clean(lines);
		const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
		CHECK(cleaned.find("Mai") == std::string::npos && cleaned.find("mai") == std::string::npos && took < 20.0); // it took minutes where all behind a name was moved each time
	}

	// Dumps
	{
		const std::string other("\x01\x02\xFF\x00\x7F", 5u);
		std::string dump = "MDMP" + other + Wide(u"C:\\Users\\Mai Anh\\AppData\\mod.dll") + std::string(2u, '\0') + other + "c:/users/mai anh/x" + other + Wide(u"on MAI-PC") + other + Wide(u"Vi\u1EC7t") +
			std::string(2u, '\0') + "by Vi\xE1\xBB\x87t" + std::string(3u, '\0') + Wide(u"Lan") + std::string(2u, '\0') + Wide(u"Landed") + Wide(u" An ");
		const std::string was = dump;
		CHECK(WriteOverNames(dump, names, wide) == 6u && dump.size() == was.size());
		CHECK(dump.find(Wide(u"C:\\Users\\xxxxxxx\\AppData\\mod.dll")) == was.find(Wide(u"C:\\Users\\Mai Anh\\AppData\\mod.dll")));
		CHECK(dump.find("c:/users/xxxxxxx/x") == was.find("c:/users/mai anh/x") && dump.find(Wide(u"on xxxxxx")) != std::string::npos);
		CHECK(dump.find("by xxxxxx") != std::string::npos && dump.find(Wide(u"xxx")) != std::string::npos && dump.find(Wide(u"Landed")) != std::string::npos && dump.find(Wide(u" An ")) != std::string::npos);
		size_t changed = 0u;
		for (size_t i = 0; i < dump.size(); ++i)
			changed += dump[i] != was[i];
		CHECK(changed == 7u * 2u - 7u + 7u + 6u + 4u + 1u + 6u + 3u); // of Windows' letters only the lower byte, but both of the one that isn't from ASCII
		CHECK(WriteOverNames(dump, names, wide) == 2u); // the folders of users are there as before, and nothing is lost by another time

		// Right behind another text in the memory, with one byte for a letter before two and the other way round, and before a number that looks like a letter
		for (auto [near, after] : { std::pair(std::string("a game\0", 7u) + Wide(u"MAI-PC"), std::string("a game\0", 7u) + Wide(u"xxxxxx")),
				 std::pair(Wide(u"a game\0"sv) + "mai-pc", Wide(u"a game\0"sv) + "xxxxxx"), std::pair(Wide(u"mai-pcA\0"sv), Wide(u"xxxxxxA\0"sv)) })
			CHECK(WriteOverNames(near, names, wide) == 1u && near == after);
		for (std::string word : { std::string("on mai-pc2x or _MAI-PC or so MAI-PCs."), Wide(u"on mai-pc2x or _MAI-PC or so MAI-PCs."), Wide(u"Slang, Landed") })
		{
			const std::string same = word;
			CHECK(WriteOverNames(word, names, wide) == 0u && word == same); // as in a text
		}

		// Somebody else's folder, one at the very end, one that is none, and one that is no text any more
		std::string ends = Wide(u"\\Users\\somebody");
		CHECK(WriteOverNames(ends, {}, {}) == 1u && ends == Wide(u"\\Users\\xxxxxxxx"));
		for (std::string none : { Wide(u"\\Users\\"), Wide(u"\\Users"), Wide(u"\\Usersx\\a\\"), std::string("\\Users\\\x01\x02"), std::string("\\"), std::string(), "\\users\\" + std::string(200u, 'a') })
		{
			const std::string same = none;
			CHECK(WriteOverNames(none, names, wide) == 0u && none == same);
		}
		std::string cut = Wide(u"Mai Anh");
		cut.pop_back();
		CHECK(WriteOverNames(cut, names, wide) == 0u);
	}

	// Long logs
	{
		const std::string both = BothEnds("first\nsecond\nthi", "rd\nlast\n", 1000u);
		CHECK(both == "first\nsecond\n\n[982 bytes were here]\n\nlast\n");
		CHECK(BothEnds("one", "two", 6u) == "one\n[0 bytes were here]\n\ntwo");
	}

	// OptiScaler's log
	{
		const OptiScalersLog none, plain("true", "auto"), off("auto", ""), named("TRUE", "logs\\mine.txt"), rooted("1", "D:\\logs\\mine.log"), dots("false", "a.b.log"), hidden("true", ".log");
		CHECK(!none.on && none.stem == "OptiScaler" && none.folder.empty());
		CHECK(plain.on && plain.stem == "OptiScaler" && plain.folder.empty() && !off.on && off.stem == "OptiScaler");
		CHECK(named.on && named.stem == "mine" && named.folder.empty()); // it's put beside OptiScaler all the same
		CHECK(rooted.on && rooted.stem == "mine" && rooted.folder == "D:\\logs\\" && !dots.on && dots.stem == "a.b" && hidden.stem == ".log");
	}

	CHECK(NvidiasNumber("32.0.15.9144") == "591.44" && NvidiasNumber("31.0.15.3742") == "537.42");
	CHECK(NvidiasNumber("").empty() && NvidiasNumber("591.44").empty() && NvidiasNumber("32.0.15.914").empty() && NvidiasNumber("32.0.x.9144").empty());
	CHECK(SizeOf(0u) == "0 bytes" && SizeOf(1023u) == "1023 bytes" && SizeOf(2048u) == "2 KB" && SizeOf(3u << 20u) == "3.0 MB");

	std::printf("report_policy_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed == 0 ? 0 : 1;
}
