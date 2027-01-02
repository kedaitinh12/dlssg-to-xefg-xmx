#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The menus in other languages. The English words stay in the code, where a menu draws them, and are the keys: a language is a file
// languages/<code>.po beside the mod's dll (gettext's format, languages/README.txt) that says what each of them is in it. Whatever isn't in
// the file is shown in English, so a new line in a menu needs nothing here. Without a language nothing is looked up at all.
//
// Words(text) is the whole of it for who draws. OptiScaler's tab gets there through TranslatedApi.h, the standalone menu through
// standalone/MenuWords.h, so neither menu calls it for each line.
//
// A text with numbers or names in it has {} for each: "Generating {}x" is the key of "Generating 3x".

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace menu_language
{

// ---- UTF-8 -------------------------------------------------------------------------------------------------------------------------------

// The letter at i, which goes on to the next one. What isn't UTF-8 counts as U+FFFD, a byte at a time
inline char32_t Next(std::string_view s, size_t& i) noexcept
{
	const auto byte = [&](size_t at) { return static_cast<unsigned char>(s[at]); };
	const unsigned char c = byte(i++);
	if (c < 0x80u)
		return c;
	const size_t more = c >= 0xF0u && c < 0xF5u ? 3u : c >= 0xE0u && c < 0xF0u ? 2u : c >= 0xC2u && c < 0xE0u ? 1u : 0u;
	if (more == 0u || i + more > s.size())
		return 0xFFFDu;
	char32_t v = c & (0x3Fu >> more);
	for (size_t k = 0u; k < more; ++k)
	{
		if ((byte(i + k) & 0xC0u) != 0x80u)
			return 0xFFFDu;
		v = (v << 6u) | (byte(i + k) & 0x3Fu);
	}
	i += more;
	return v;
}

inline void Append(std::string& to, char32_t c)
{
	if (c < 0x80u)
		to.push_back(static_cast<char>(c));
	else if (c < 0x800u)
	{
		to.push_back(static_cast<char>(0xC0u | (c >> 6u)));
		to.push_back(static_cast<char>(0x80u | (c & 0x3Fu)));
	}
	else if (c < 0x10000u)
	{
		to.push_back(static_cast<char>(0xE0u | (c >> 12u)));
		to.push_back(static_cast<char>(0x80u | ((c >> 6u) & 0x3Fu)));
		to.push_back(static_cast<char>(0x80u | (c & 0x3Fu)));
	}
	else
	{
		to.push_back(static_cast<char>(0xF0u | (c >> 18u)));
		to.push_back(static_cast<char>(0x80u | ((c >> 12u) & 0x3Fu)));
		to.push_back(static_cast<char>(0x80u | ((c >> 6u) & 0x3Fu)));
		to.push_back(static_cast<char>(0x80u | (c & 0x3Fu)));
	}
}

// ---- Which letters a font has -----------------------------------------------------------------------------------------------------------------

using Ranges = std::vector<std::pair<char32_t, char32_t>>; // both ends are in it

inline bool Has(const Ranges& letters, char32_t c) noexcept
{
	return c < 0x20u || std::any_of(letters.begin(), letters.end(), [c](const auto& r) { return c >= r.first && c <= r.second; });
}

// What a .ttf, .otf or .ttc (its first font) can draw. Empty: it couldn't be read
inline Ranges LettersOf(std::string_view font)
{
	const auto at = [&](size_t i, size_t bytes) -> uint32_t {
		if (i > font.size() || font.size() - i < bytes)
			return 0u;
		uint32_t v = 0u;
		for (size_t k = 0u; k < bytes; ++k)
			v = (v << 8u) | static_cast<unsigned char>(font[i + k]);
		return v;
	};
	const size_t start = font.substr(0u, 4u) == "ttcf" ? at(12u, 4u) : 0u;
	size_t cmap = 0u;
	for (size_t i = 0u, n = at(start + 4u, 2u); i < n; ++i)
		if (const size_t entry = start + 12u + i * 16u; at(entry, 4u) == 0x636D6170u) // cmap
			cmap = at(entry + 8u, 4u);
	Ranges out;
	if (cmap == 0u)
		return out;
	size_t format4 = 0u, format12 = 0u;
	for (size_t i = 0u, n = at(cmap + 2u, 2u); i < n; ++i)
	{
		const size_t entry = cmap + 4u + i * 8u;
		const uint32_t platform = at(entry, 2u), encoding = at(entry + 2u, 2u);
		if (platform != 0u && !(platform == 3u && (encoding == 1u || encoding == 10u)))
			continue;
		const size_t table = cmap + at(entry + 4u, 4u);
		if (at(table, 2u) == 4u)
			format4 = table;
		else if (at(table, 2u) == 12u)
			format12 = table;
	}
	if (format12 != 0u)
		for (size_t i = 0u, n = (std::min)(at(format12 + 12u, 4u), 65536u); i < n; ++i)
		{
			const size_t group = format12 + 16u + i * 12u;
			if (at(group, 4u) <= at(group + 4u, 4u))
				out.emplace_back(at(group, 4u), at(group + 4u, 4u));
		}
	else if (format4 != 0u)
		for (size_t i = 0u, n = at(format4 + 6u, 2u) / 2u; i < n; ++i)
		{
			const uint32_t last = at(format4 + 14u + i * 2u, 2u), first = at(format4 + 16u + n * 2u + i * 2u, 2u);
			if (first <= last && first != 0xFFFFu)
				out.emplace_back(first, last);
		}
	return out;
}

inline std::string ReadAll(const std::filesystem::path& path, uintmax_t most)
{
	std::error_code ec;
	const auto size = std::filesystem::file_size(path, ec);
	if (ec || size == 0u || size > most)
		return {};
	std::ifstream file(path, std::ios::binary);
	std::string all(static_cast<size_t>(size), '\0');
	return file.read(all.data(), static_cast<std::streamsize>(all.size())) ? all : std::string();
}

inline Ranges LettersOfFile(const std::filesystem::path& font) { return LettersOf(ReadAll(font, 64u << 20u)); }

// OptiScaler's own menu font, Hack: no letters with two marks, which Vietnamese has (U+1EA0 to U+1EF9 but for six)
inline Ranges LettersOfHack() { return { { 0x20u, 0x24Fu }, { 0x370u, 0x3FFu }, { 0x400u, 0x4FFu }, { 0x1EBCu, 0x1EBDu }, { 0x1EF2u, 0x1EF3u }, { 0x1EF8u, 0x1EF9u }, { 0x2010u, 0x2026u } }; }
// And what Dear ImGui brings
inline Ranges LettersOfImGui() { return { { 0x20u, 0xFFu } }; }

// A Vietnamese letter without the mark for its tone, the same letter else
constexpr char32_t WithoutTone(char32_t c) noexcept
{
	constexpr char32_t of[] = U"AA\u00C2\u00C2\u00C2\u00C2\u00C2\u0102\u0102\u0102\u0102\u0102" U"EEE\u00CA\u00CA\u00CA\u00CA\u00CA" U"II"
		U"OO\u00D4\u00D4\u00D4\u00D4\u00D4\u01A0\u01A0\u01A0\u01A0\u01A0" U"UU\u01AF\u01AF\u01AF\u01AF\u01AF" U"YYYY";
	static_assert(std::size(of) == 46u);
	if (c < 0x1EA0u || c > 0x1EF9u)
		return c;
	const char32_t upper = of[(c - 0x1EA0u) / 2u];
	if ((c & 1u) == 0u)
		return upper;
	return upper == 0x102u || upper == 0x1A0u || upper == 0x1AFu ? upper + 1u : upper + 32u;
}

// ---- A language's file ---------------------------------------------------------------------------------------------------------------------

struct Pattern
{
	std::vector<std::string> english;                    // what is between the {}
	std::vector<std::pair<std::string, size_t>> own;     // text, and which {} comes after it
	std::string end;
	size_t letters = 0u;                                 // in english
};

struct Catalog
{
	std::string code, name; // "vi", and what it calls itself
	std::unordered_map<std::string, std::string> words; // the keys as Key makes them
	std::vector<Pattern> patterns;                      // the ones with more text in them first
};

// Line breaks count as a space, so that a description may be broken into other lines in the code
inline std::string Key(std::string_view text)
{
	std::string key;
	key.reserve(text.size());
	for (const char c : text)
	{
		if (c != ' ' && c != '\n' && c != '\r' && c != '\t')
			key.push_back(c);
		else if (!key.empty() && key.back() != ' ') // none at the start
			key.push_back(' ');
	}
	while (!key.empty() && key.back() == ' ')
		key.pop_back();
	return key;
}

inline bool IsLetter(char c) noexcept { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || static_cast<unsigned char>(c) >= 0x80u; }

// False: the two don't have the same {}, or there is nothing in the English one to know it by
inline bool MakePattern(std::string_view english, std::string_view own, Pattern& out)
{
	out = {};
	for (size_t from = 0u;;)
	{
		const size_t at = english.find("{}", from);
		out.english.emplace_back(english.substr(from, at == std::string_view::npos ? at : at - from));
		if (at == std::string_view::npos)
			break;
		from = at + 2u;
	}
	for (size_t i = 0u; i < out.english.size(); ++i)
	{
		out.letters += static_cast<size_t>(std::count_if(out.english[i].begin(), out.english[i].end(), IsLetter));
		if (i != 0u && i + 1u < out.english.size() && out.english[i].empty())
			return false; // two {} beside each other: nothing says where one ends
	}
	if (out.letters < 2u)
		return false;
	const size_t holes = out.english.size() - 1u;
	std::vector<bool> used(holes);
	std::string text;
	size_t next = 0u;
	for (size_t i = 0u; i < own.size(); ++i)
	{
		size_t which = holes, length = 0u;
		if (own.substr(i, 2u) == "{}")
			which = next, length = 2u;
		else if (own[i] == '{' && i + 2u < own.size() && own[i + 1u] >= '0' && own[i + 1u] <= '9' && own[i + 2u] == '}')
			which = static_cast<size_t>(own[i + 1u] - '0'), length = 3u;
		if (length == 0u)
		{
			text.push_back(own[i]);
			continue;
		}
		if (which >= holes || used[which])
			return false;
		used[which] = true;
		++next;
		out.own.emplace_back(std::move(text), which);
		text.clear();
		i += length - 1u;
	}
	out.end = std::move(text);
	return std::find(used.begin(), used.end(), false) == used.end();
}

// What is in one line's quotes: msgid "..." or a further "..."
inline bool Quoted(std::string_view line, std::string& to)
{
	const size_t first = line.find('"'), last = line.rfind('"');
	if (first == std::string_view::npos || last == first)
		return false;
	for (size_t i = first + 1u; i < last; ++i)
	{
		if (line[i] != '\\' || i + 1u >= last)
		{
			to.push_back(line[i]);
			continue;
		}
		const char c = line[++i];
		to.push_back(c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c);
	}
	return true;
}

// Calls f(english, own, unsure) for each entry, the first of which has an empty English one: the head of the file
template<typename F>
void EachEntry(std::string_view file, F&& f)
{
	std::string english, own;
	bool unsure = false, nextUnsure = false;
	enum { None, English, Own } in = None;
	const auto done = [&] {
		if (in == Own)
			f(english, own, unsure);
		english.clear();
		own.clear();
	};
	if (file.substr(0u, 3u) == "\xEF\xBB\xBF")
		file.remove_prefix(3u);
	while (!file.empty())
	{
		const size_t end = file.find('\n');
		std::string_view line = file.substr(0u, end);
		file.remove_prefix(end == std::string_view::npos ? file.size() : end + 1u);
		while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
			line.remove_suffix(1u);
		while (!line.empty() && (line.front() == ' ' || line.front() == '\t'))
			line.remove_prefix(1u);
		if (line.substr(0u, 2u) == "#," && line.find("fuzzy") != std::string_view::npos)
			nextUnsure = true;
		else if (line.substr(0u, 6u) == "msgid ")
		{
			done();
			in = English;
			unsure = std::exchange(nextUnsure, false);
			Quoted(line, english);
		}
		else if (line.substr(0u, 7u) == "msgstr " && in == English)
		{
			in = Own;
			Quoted(line, own);
		}
		else if (!line.empty() && line.front() == '"' && in != None)
			Quoted(line, in == English ? english : own);
	}
	done();
}

// A line of the head of the file: "X-Menu-Name: Tiếng Việt"
inline std::string HeadLine(std::string_view head, std::string_view name)
{
	while (!head.empty())
	{
		const size_t end = head.find('\n');
		std::string_view line = head.substr(0u, end);
		head.remove_prefix(end == std::string_view::npos ? head.size() : end + 1u);
		if (line.substr(0u, name.size()) != name || line.substr(name.size(), 1u) != ":")
			continue;
		line.remove_prefix(name.size() + 1u);
		return Key(line);
	}
	return {};
}

inline Catalog Parse(std::string_view file)
{
	Catalog c;
	EachEntry(file, [&](const std::string& english, const std::string& own, bool unsure) {
		if (english.empty())
			c.name = HeadLine(own, "X-Menu-Name");
		else if (own.empty() || unsure)
			return;
		else if (english.find("{}") == std::string::npos)
			c.words.emplace(Key(english), own);
		else if (Pattern p; MakePattern(Key(english), own, p))
			c.patterns.push_back(std::move(p));
	});
	std::stable_sort(c.patterns.begin(), c.patterns.end(), [](const Pattern& a, const Pattern& b) { return a.letters > b.letters; });
	return c;
}

// ---- Looking words up -----------------------------------------------------------------------------------------------------------------------

// Lines of at most so many letters. The breaks that are there stay
inline std::string Wrapped(std::string_view text, size_t most)
{
	std::string out;
	size_t inLine = 0u;
	bool fresh = true;
	for (size_t from = 0u; from <= text.size();)
	{
		const size_t end = (std::min)(text.find_first_of(" \n", from), text.size());
		const std::string_view word = text.substr(from, end - from);
		const size_t letters = static_cast<size_t>(std::count_if(word.begin(), word.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0u) != 0x80u; }));
		if (!fresh)
		{
			const bool full = inLine + 1u + letters > most;
			out.push_back(full ? '\n' : ' ');
			inLine = full ? 0u : inLine + 1u;
		}
		out += word;
		inLine += letters;
		fresh = end < text.size() && text[end] == '\n';
		if (fresh)
		{
			out.push_back('\n');
			inLine = 0u;
		}
		from = end + 1u;
	}
	return out;
}

inline const std::string* Exact(const Catalog& c, const std::string& key)
{
	const auto it = c.words.find(key);
	return it == c.words.end() ? nullptr : &it->second;
}

inline bool Look(const Catalog& c, const std::string& key, std::string& out, int depth = 0);

inline bool Match(const Catalog& c, const Pattern& p, const std::string& key, std::string& out, int depth)
{
	const std::string& first = p.english.front();
	const std::string& last = p.english.back();
	if (key.size() < first.size() + last.size() || key.compare(0u, first.size(), first) != 0 || key.compare(key.size() - last.size(), last.size(), last) != 0)
		return false;
	const size_t end = key.size() - last.size();
	std::vector<std::string> holes;
	size_t from = first.size();
	for (size_t i = 1u; i + 1u < p.english.size(); ++i)
	{
		const size_t at = key.find(p.english[i], from);
		if (at == std::string::npos || at + p.english[i].size() > end)
			return false;
		holes.push_back(key.substr(from, at - from));
		from = at + p.english[i].size();
	}
	holes.push_back(key.substr(from, end - from));
	out.clear();
	for (const auto& [text, which] : p.own)
	{
		std::string inside;
		out += text;
		out += Look(c, holes[which], inside, depth + 1) ? inside : holes[which];
	}
	out += p.end;
	return true;
}

inline bool Look(const Catalog& c, const std::string& key, std::string& out, int depth)
{
	if (!std::any_of(key.begin(), key.end(), IsLetter))
		return false;
	if (const std::string* own = Exact(c, key))
	{
		out = *own;
		return true;
	}
	if (depth < 2)
		for (const Pattern& p : c.patterns)
			if (Match(c, p, key, out, depth))
				return true;
	// A sentence that the code puts a full stop after
	if (key.size() > 1u && key.back() == '.')
		if (const std::string* own = Exact(c, key.substr(0u, key.size() - 1u)))
		{
			out = *own + ".";
			return true;
		}
	return false;
}

// One paragraph. Where it isn't in the file as a whole, the lines that are, together or alone: descriptions are put together from several
inline std::string Paragraph(const Catalog& c, std::string_view text)
{
	std::string own;
	std::vector<std::string_view> lines;
	size_t longest = 0u;
	for (size_t from = 0u;;)
	{
		const size_t end = text.find('\n', from);
		lines.push_back(text.substr(from, end == std::string_view::npos ? end : end - from));
		longest = (std::max)(longest, lines.back().size());
		if (end == std::string_view::npos)
			break;
		from = end + 1u;
	}
	const auto fit = [&](const std::string& s) { return lines.size() > 1u ? Wrapped(s, (std::max)(longest, size_t{ 100u })) : s; };
	if (Look(c, Key(text), own))
		return fit(own);
	if (lines.size() == 1u)
		return std::string(text);
	std::string out;
	for (size_t i = 0u; i < lines.size();)
	{
		size_t took = 0u;
		for (size_t n = lines.size() - i; n > 0u && took == 0u; --n)
			if (Look(c, Key(std::string_view(lines[i].data(), static_cast<size_t>(lines[i + n - 1u].data() + lines[i + n - 1u].size() - lines[i].data()))), own))
				took = n;
		if (i != 0u)
			out.push_back('\n');
		out += took != 0u ? fit(own) : std::string(lines[i]);
		i += (std::max)(took, size_t{ 1u });
	}
	return out;
}

inline std::string Translate(const Catalog& c, std::string_view text)
{
	// The space around it stays: lines are put together from parts
	const size_t first = text.find_first_not_of(" \n"), last = text.find_last_not_of(" \n");
	if (first == std::string_view::npos)
		return std::string(text);
	std::string out(text.substr(0u, first));
	const std::string_view inner = text.substr(first, last + 1u - first);
	for (size_t from = 0u;;)
	{
		const size_t end = inner.find("\n\n", from);
		out += Paragraph(c, inner.substr(from, end == std::string_view::npos ? end : end - from));
		if (end == std::string_view::npos)
			break;
		out += "\n\n";
		from = end + 2u;
	}
	out += text.substr(last + 1u);
	return out;
}

// The printf conversions of a slider's format, which a translation has to have as well
inline std::string Conversions(std::string_view format)
{
	std::string all;
	for (size_t i = 0u; i < format.size(); ++i)
	{
		if (format[i] != '%')
			continue;
		const size_t from = i++;
		while (i < format.size() && std::string_view("-+ #0123456789.*hlLqjzt").find(format[i]) != std::string_view::npos)
			++i;
		if (i < format.size())
			all.append(format.substr(from, i + 1u - from));
		else
			all.push_back('!'); // a % at the end
	}
	return all;
}

// Marks that the font hasn't are left out. False: letters are missing even so, and the language can't be shown
inline bool FitTo(Catalog& c, const Ranges& letters, bool& changed)
{
	bool ok = true;
	changed = false;
	const auto fit = [&](std::string& s) {
		std::string out;
		for (size_t i = 0u; i < s.size();)
		{
			char32_t l = Next(s, i);
			if (!Has(letters, l))
			{
				const char32_t plain = WithoutTone(l);
				if (plain == l || !Has(letters, plain))
					ok = false;
				l = plain;
				changed = true;
			}
			Append(out, l);
		}
		s = std::move(out);
	};
	for (auto& [key, own] : c.words)
		fit(own);
	for (Pattern& p : c.patterns)
	{
		for (auto& part : p.own)
			fit(part.first);
		fit(p.end);
	}
	return ok;
}

// ---- The one in use ---------------------------------------------------------------------------------------------------------------------------

enum class Font : uint8_t
{
	Fits,
	WithoutMarks, // it lacks some letters with two marks, they're shown with one
	Lacks,        // it can't show the language, the menu is in English
};

struct Language
{
	std::string code, name;
	std::filesystem::path file;
};

struct State
{
	std::vector<Language> all{ { "", "English", {} } };
	std::string chosen;  // the code. Empty: English
	Catalog words;       // of the one that is shown. Empty: English
	Ranges letters;      // of the menu's font. Empty: every letter
	Font font = Font::Fits;
	bool on = false;     // words has any
	bool started = false;
	std::unordered_map<std::string, std::string> longOnes; // descriptions, which a menu asks for in every picture
};
inline State gState;

inline bool IsCode(std::string_view code) noexcept
{
	return !code.empty() && code.size() <= 16u &&
		std::all_of(code.begin(), code.end(), [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_'; });
}

inline constexpr uintmax_t kLargestFile = 4u << 20u;

inline const std::vector<Language>& Languages() noexcept { return gState.all; }
inline const std::string& Chosen() noexcept { return gState.chosen; }
inline Font FontSays() noexcept { return gState.font; }

// Empty or unknown: English. On the thread that draws the menu
inline void Choose(std::string_view code)
{
	State& s = gState;
	s.words = {};
	s.longOnes.clear();
	s.font = Font::Fits;
	s.chosen.clear();
	for (const Language& l : s.all)
		if (!l.code.empty() && l.code == code)
		{
			s.chosen = l.code;
			s.words = Parse(ReadAll(l.file, kLargestFile));
			s.words.code = l.code;
			bool changed = false;
			if (!s.letters.empty() && !FitTo(s.words, s.letters, changed))
			{
				s.font = Font::Lacks;
				s.words = {};
			}
			else if (changed)
				s.font = Font::WithoutMarks;
		}
	s.on = !s.words.words.empty() || !s.words.patterns.empty();
}

// Whether such a font has all of a language's letters
inline bool Shows(std::string_view code, const Ranges& letters)
{
	for (const Language& l : gState.all)
		if (!l.code.empty() && l.code == code)
		{
			Catalog c = Parse(ReadAll(l.file, kLargestFile));
			bool changed = false;
			return FitTo(c, letters, changed) && !changed;
		}
	return true;
}

inline size_t Lines() noexcept { return gState.words.words.size() + gState.words.patterns.size(); }

// Another font, or the first one
inline void SetLetters(Ranges letters)
{
	gState.letters = std::move(letters);
	Choose(std::string(gState.chosen));
}

// Once, by whoever comes first: in the standalone the mod's own tab comes after it, and gets false
inline bool Start(const std::filesystem::path& folder, std::string_view code, Ranges letters)
{
	State& s = gState;
	if (std::exchange(s.started, true))
		return false;
	s.letters = std::move(letters);
	std::error_code ec;
	for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
	{
		const std::filesystem::path& file = it->path();
		const auto own = file.stem().u8string();
		const std::string name(own.begin(), own.end());
		if (file.extension() != ".po" || !IsCode(name))
			continue;
		const Catalog c = Parse(ReadAll(file, kLargestFile));
		if (!c.words.empty())
			s.all.push_back({ name, c.name.empty() ? name : c.name, file });
	}
	std::sort(s.all.begin() + 1, s.all.end(), [](const Language& a, const Language& b) { return a.code < b.code; });
	Choose(code);
	return true;
}

inline std::string Words(std::string_view text)
{
	State& s = gState;
	if (!s.on || text.empty())
		return std::string(text);
	if (text.size() < 160u)
		return Translate(s.words, text);
	if (const auto it = s.longOnes.find(std::string(text)); it != s.longOnes.end())
		return it->second;
	if (s.longOnes.size() >= 1000u)
		s.longOnes.clear();
	return s.longOnes.emplace(std::string(text), Translate(s.words, text)).first->second;
}

// A widget's label. Dear ImGui tells widgets apart by it, so the English one stays behind the ##, which isn't shown
inline std::string Label(std::string_view label)
{
	if (!gState.on)
		return std::string(label);
	const size_t hidden = label.find("##");
	const std::string_view shown = label.substr(0u, hidden);
	std::string own = Words(shown);
	if (own == shown)
		return std::string(label);
	return own.append("##").append(label);
}

// What a slider shows, with the number's %d in it
inline std::string SliderFormat(std::string_view format)
{
	if (!gState.on)
		return std::string(format);
	const std::string* own = Exact(gState.words, Key(format));
	return own && Conversions(*own) == Conversions(format) ? *own : std::string(format);
}

// The names of the languages, for a list to pick from
inline std::vector<std::string> Names()
{
	std::vector<std::string> names;
	for (const Language& l : gState.all)
	{
		std::string shown;
		for (size_t i = 0u; i < l.name.size();)
		{
			char32_t c = Next(l.name, i);
			if (!gState.letters.empty() && !Has(gState.letters, c))
				c = WithoutTone(c);
			if (!gState.letters.empty() && !Has(gState.letters, c))
			{
				shown = l.code;
				break;
			}
			Append(shown, c);
		}
		names.push_back(shown);
	}
	return names;
}
inline int ChosenIndex() noexcept
{
	for (size_t i = 0u; i < gState.all.size(); ++i)
		if (gState.all[i].code == gState.chosen)
			return static_cast<int>(i);
	return 0;
}

} // namespace menu_language
