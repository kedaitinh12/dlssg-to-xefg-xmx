#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a report for somebody else is made of: a zip, texts without the names of the player and of the machine, dumps in which these are written over, and the
// beginning and the end of a log that is too long to be sent. The standalone's "Record a test" (src/standalone/TestRunPolicy.h) and the menu's "Make a report"
// (Report.h) use the same.
//
// Nothing of Windows in here, so tests/vulkan_runtime/report_policy_test.cpp and tests/standalone/pacer_test.cpp can go through it.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace xemfg_report
{

namespace detail
{
inline constexpr std::string_view kUsers[] = { "users", "home", "documents and settings" }; // the folders in which everybody has one

template <class C> constexpr C Lower(C c) noexcept { return c >= C('A') && c <= C('Z') ? static_cast<C>(c + 32) : c; }
template <class C> constexpr bool Slash(C c) noexcept { return c == C('\\') || c == C('/'); }
template <class C> constexpr bool EndsName(C c) noexcept // of a file or a folder. Nothing of these can be in one
{
	return Slash(c) || (c < 128 && std::string_view("\"'\r\n\t<>|*?:;,").find(static_cast<char>(c)) != std::string_view::npos);
}
} // namespace detail

// Without the names in it: what stands behind a folder of users in a path, and the given ones as whole words. For logs in UTF-8
inline std::string WithoutNames(std::string text, const std::vector<std::string>& names)
{
	using namespace detail;
	const auto same = [&text](size_t at, std::string_view word) {
		if (at + word.size() > text.size())
			return false;
		for (size_t i = 0; i < word.size(); ++i)
			if (Lower(text[at + i]) != Lower(word[i]))
				return false;
		return true;
	};
	// What is kept goes over into another text, as moving the rest for each of them takes seconds in a log of some MB
	std::string out;
	size_t kept = 0u;
	const auto replace = [&](size_t from, size_t to) {
		out.append(text, kept, from - kept).append("player");
		kept = to;
	};
	const auto through = [&] {
		if (kept == 0u)
			return;
		out.append(text, kept);
		text.swap(out);
		out.clear();
		kept = 0u;
	};
	for (const std::string_view folder : kUsers)
	{
		for (size_t at = 1u; at < text.size(); ++at)
		{
			if (!Slash(text[at - 1u]) || !same(at, folder))
				continue;
			size_t from = at + folder.size();
			if (from >= text.size() || !Slash(text[from]))
				continue;
			while (from < text.size() && Slash(text[from])) // twice in what is written as JSON
				++from;
			size_t to = from;
			while (to < text.size() && !EndsName(text[to]))
				++to;
			if (to > from)
				replace(from, to);
			at = to > from ? to - 1u : from;
		}
		through();
	}
	const auto letter = [](char c) { return (c >= '0' && c <= '9') || (Lower(c) >= 'a' && Lower(c) <= 'z') || c == '_' || (static_cast<unsigned char>(c) & 0x80u) != 0u; };
	for (const std::string& name : names)
	{
		if (name.size() < 3u) // would hit half of the log
			continue;
		for (size_t at = 0u; at + name.size() <= text.size();)
		{
			const size_t to = at + name.size();
			if (same(at, name) && (at == 0u || !letter(text[at - 1u])) && (to == text.size() || !letter(text[to])))
			{
				replace(at, to);
				at = to;
			}
			else
				++at;
		}
		through();
	}
	return text;
}

namespace detail
{
// Bytes: 1 or 2 for a letter, the lower one first
template <size_t Bytes, class Name> size_t WriteOver(std::string& in, const std::vector<Name>& names, size_t shortest)
{
	constexpr size_t kLongest = 64u; // a folder's name. More is no name but whatever lies there
	const size_t size = in.size();
	const auto at = [&in](size_t place) -> uint32_t {
		const uint32_t low = static_cast<uint8_t>(in[place]);
		if constexpr (Bytes == 1u)
			return low;
		else
			return low | static_cast<uint32_t>(static_cast<uint8_t>(in[place + 1u])) << 8u;
	};
	const auto same = [&](size_t place, const auto& word) {
		if (place + word.size() * Bytes > size)
			return false;
		for (size_t i = 0; i < word.size(); ++i)
			if (Lower(at(place + i * Bytes)) != Lower(static_cast<uint32_t>(static_cast<std::conditional_t<Bytes == 1u, uint8_t, uint16_t>>(word[i]))))
				return false;
		return true;
	};
	const auto over = [&](size_t from, size_t to) {
		for (size_t i = from; i < to; i += Bytes)
		{
			in[i] = 'x';
			if constexpr (Bytes == 2u)
				in[i + 1u] = '\0';
		}
	};
	// Is it in a longer word? One letter beside it doesn't say that, two do: the end of a text with a byte for a letter looks like one with two
	const auto letter = [](uint32_t c) { return (c >= '0' && c <= '9') || (Lower(c) >= 'a' && Lower(c) <= 'z') || c == '_'; };
	const auto shown = [](uint32_t c) { return c >= 32u && c < 127u; };
	const auto inWord = [&](size_t from, size_t to) {
		return (from >= 2u * Bytes && letter(at(from - Bytes)) && shown(at(from - 2u * Bytes))) || (to + 2u * Bytes <= size && letter(at(to)) && shown(at(to + Bytes)));
	};
	std::array<bool, 256> begins{}; // by the first byte, for a look at most places only
	for (const Name& name : names)
		if (name.size() >= shortest)
			begins[Lower(static_cast<uint32_t>(static_cast<uint8_t>(name[0])))] = true;
	size_t count = 0u;
	for (size_t place = 0u; place + Bytes <= size; ++place)
	{
		const uint32_t c = at(place);
		if (Slash(c))
		{
			for (const std::string_view folder : kUsers)
			{
				if (!same(place + Bytes, folder))
					continue;
				size_t from = place + (1u + folder.size()) * Bytes;
				if (from + Bytes > size || !Slash(at(from)))
					continue;
				while (from + Bytes <= size && Slash(at(from)))
					from += Bytes;
				size_t to = from;
				while (to + Bytes <= size && to - from <= kLongest * Bytes && at(to) >= 32u && !EndsName(at(to)))
					to += Bytes;
				if (to == from || to - from > kLongest * Bytes)
					continue;
				over(from, to);
				++count;
			}
			continue;
		}
		if (!begins[Lower(c & 255u)])
			continue;
		for (const Name& name : names)
		{
			const size_t to = place + name.size() * Bytes;
			if (name.size() < shortest || !same(place, name) || inWord(place, to))
				continue;
			over(place, to);
			++count;
			break;
		}
	}
	return count;
}
} // namespace detail

// The same for a dump. Everything in there has its place, so as many x are written over a name: in text with a byte for a letter, and in Windows' own with two.
// Names of three letters only in the latter: three bytes are found in any memory. Returns how many there were
inline size_t WriteOverNames(std::string& dump, const std::vector<std::string>& names, const std::vector<std::u16string>& wide)
{
	return detail::WriteOver<1u>(dump, names, 4u) + detail::WriteOver<2u>(dump, wide, 3u);
}

// Of a file that is too long: what stands at its beginning says what was started with what, and its end what went wrong. Both in whole lines
inline std::string BothEnds(std::string head, std::string tail, uint64_t size)
{
	if (const size_t last = head.rfind('\n'); last != std::string::npos)
		head.resize(last + 1u);
	if (const size_t first = tail.find('\n'); first != std::string::npos)
		tail.erase(0u, first + 1u);
	const uint64_t there = head.size() + tail.size();
	return head + "\n[" + std::to_string(size > there ? size - there : 0u) + " bytes were here]\n\n" + tail;
}

inline std::string SizeOf(uint64_t bytes)
{
	if (bytes < 1024u)
		return std::to_string(bytes) + " bytes";
	char t[32];
	const double kilobytes = static_cast<double>(bytes) / 1024.0;
	std::snprintf(t, sizeof(t), kilobytes < 1024.0 ? "%.0f KB" : "%.1f MB", kilobytes < 1024.0 ? kilobytes : kilobytes / 1024.0);
	return t;
}

// NVIDIA's own number of a driver, which is in the last five digits of Windows': 591.44 of 32.0.15.9144. Empty: it isn't of that form
inline std::string NvidiasNumber(std::string_view windows)
{
	std::string digits;
	size_t last = 0u; // how many there are behind the last dot
	for (const char c : windows)
		if (c == '.')
			last = 0u;
		else if (c < '0' || c > '9')
			return {};
		else
		{
			digits += c;
			++last;
		}
	if (std::count(windows.begin(), windows.end(), '.') != 3 || last != 4u || digits.size() < 5u)
		return {};
	return digits.substr(digits.size() - 5u, 3u) + "." + digits.substr(digits.size() - 2u);
}

// Where OptiScaler writes its log, by [Log] of its ini (Config.cpp of OptiScaler): a name without a folder before it is beside OptiScaler, and there the folder of
// a name that isn't from the root counts for nothing. With a log for every start the name has "_" and a number behind it
struct OptiScalersLog
{
	bool on = false;
	std::string folder; // empty: beside OptiScaler
	std::string stem = "OptiScaler";

	OptiScalersLog() = default;
	OptiScalersLog(std::string_view toFile, std::string_view name)
	{
		const auto is = [](std::string_view a, std::string_view b) {
			return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) { return detail::Lower(x) == y; });
		};
		on = is(toFile, "true") || toFile == "1";
		if (name.empty() || is(name, "auto"))
			return;
		const size_t slash = name.find_last_of("\\/");
		const bool rooted = detail::Slash(name[0]) || (name.size() > 2u && name[1] == ':');
		if (rooted && slash != std::string_view::npos)
			folder = name.substr(0u, slash + 1u);
		std::string_view file = slash == std::string_view::npos ? name : name.substr(slash + 1u);
		if (const size_t dot = file.rfind('.'); dot != std::string_view::npos && dot != 0u)
			file = file.substr(0u, dot);
		if (!file.empty())
			stem = file;
	}
};

// A zip, as every system opens it: deflate with the fixed codes, which is enough for tables and logs (a fifth of their size or less)
class Zip
{
public:
	void Add(const std::string& name, const std::string& data)
	{
		const std::string packed = Deflate(data);
		const bool pack = packed.size() < data.size();
		const std::string& body = pack ? packed : data;
		Entry e{ name, Crc(data), static_cast<uint32_t>(body.size()), static_cast<uint32_t>(data.size()), static_cast<uint32_t>(bytes.size()), static_cast<uint16_t>(pack ? 8u : 0u) };
		Four(bytes, 0x04034B50u);
		Shared(bytes, e);
		Two(bytes, 0u); // nothing more
		bytes += name;
		bytes += body;
		entries.push_back(std::move(e));
	}
	std::string Finish()
	{
		const uint32_t at = static_cast<uint32_t>(bytes.size());
		for (const Entry& e : entries)
		{
			Four(bytes, 0x02014B50u);
			Two(bytes, 20u);
			Shared(bytes, e);
			Two(bytes, 0u); // nothing more, no comment, the first disk, a file as any other
			Two(bytes, 0u);
			Two(bytes, 0u);
			Two(bytes, 0u);
			Four(bytes, 0u);
			Four(bytes, e.at);
			bytes += e.name;
		}
		const uint32_t size = static_cast<uint32_t>(bytes.size()) - at;
		Four(bytes, 0x06054B50u);
		Two(bytes, 0u);
		Two(bytes, 0u);
		Two(bytes, static_cast<uint16_t>(entries.size()));
		Two(bytes, static_cast<uint16_t>(entries.size()));
		Four(bytes, size);
		Four(bytes, at);
		Two(bytes, 0u);
		return std::move(bytes);
	}

	static uint32_t Crc(const std::string& data) noexcept
	{
		static const auto table = [] {
			std::array<uint32_t, 256> t{};
			for (uint32_t i = 0; i < 256u; ++i)
			{
				uint32_t c = i;
				for (int k = 0; k < 8; ++k)
					c = c & 1u ? 0xEDB88320u ^ c >> 1u : c >> 1u;
				t[i] = c;
			}
			return t;
		}();
		uint32_t c = ~0u;
		for (const char ch : data)
			c = table[(c ^ static_cast<uint8_t>(ch)) & 255u] ^ c >> 8u;
		return ~c;
	}

	// RFC 1951, one block with the fixed codes
	static std::string Deflate(const std::string& in)
	{
		std::string out;
		uint64_t kept = 0u;
		uint32_t bits = 0u;
		const auto put = [&](uint32_t value, uint32_t count) { // the lowest bit first
			kept |= static_cast<uint64_t>(value) << bits;
			for (bits += count; bits >= 8u; bits -= 8u, kept >>= 8u)
				out += static_cast<char>(kept & 255u);
		};
		const auto code = [&](uint32_t value, uint32_t count) { // the highest first, as codes are
			uint32_t turned = 0u;
			for (uint32_t i = 0; i < count; ++i)
				turned |= (value >> i & 1u) << (count - 1u - i);
			put(turned, count);
		};
		const auto symbol = [&](uint32_t s) {
			if (s < 144u) code(0x30u + s, 8u);
			else if (s < 256u) code(0x190u + s - 144u, 9u);
			else if (s < 280u) code(s - 256u, 7u);
			else code(0xC0u + s - 280u, 8u);
		};
		// A length or a distance: which of the groups it's in, whose first ones these are, and how far into it. e bits say that
		const auto group = [](uint32_t v, uint32_t perStep, uint32_t& index, uint32_t& extra, uint32_t& e) {
			uint32_t first = 0u, i = 0u;
			for (;; ++i)
			{
				e = i < 2u * perStep ? 0u : i / perStep - 1u;
				if (v < first + (1u << e))
					break;
				first += 1u << e;
			}
			index = i;
			extra = v - first;
		};
		const auto* const p = reinterpret_cast<const uint8_t*>(in.data());
		const uint32_t n = static_cast<uint32_t>(in.size());
		constexpr uint32_t kWindow = 32768u, kNone = ~0u;
		std::vector<uint32_t> head(1u << 15u, kNone), before(kWindow, kNone);
		const auto hash = [&](uint32_t at) { return ((p[at] | p[at + 1u] << 8u | p[at + 2u] << 16u) * 0x9E3779B1u) >> 17u; };
		const auto know = [&](uint32_t at) {
			if (at + 3u > n)
				return;
			uint32_t& h = head[hash(at)];
			before[at % kWindow] = h;
			h = at;
		};
		put(1u, 1u); // the last block
		put(1u, 2u); // by the fixed codes
		for (uint32_t at = 0u; at < n;)
		{
			uint32_t length = 0u, distance = 0u;
			if (at + 3u <= n)
			{
				const uint32_t most = (std::min)(n - at, 258u);
				uint32_t from = head[hash(at)];
				for (uint32_t looks = 0u; looks < 48u && from != kNone && at - from <= kWindow - 1u; ++looks)
				{
					uint32_t l = 0u;
					while (l < most && p[from + l] == p[at + l])
						++l;
					if (l > length)
					{
						length = l;
						distance = at - from;
						if (l == most)
							break;
					}
					const uint32_t next = before[from % kWindow];
					if (next == kNone || next >= from)
						break;
					from = next;
				}
			}
			if (length < 4u)
			{
				symbol(p[at]);
				know(at++);
				continue;
			}
			uint32_t index = 0u, extra = 0u, e = 0u;
			if (length == 258u)
				symbol(285u);
			else
			{
				group(length - 3u, 4u, index, extra, e);
				symbol(257u + index);
				put(extra, e);
			}
			group(distance - 1u, 2u, index, extra, e);
			code(index, 5u);
			put(extra, e);
			for (uint32_t i = 0; i < length; ++i)
				know(at + i);
			at += length;
		}
		symbol(256u);
		if (bits != 0u)
			out += static_cast<char>(kept & 255u);
		return out;
	}

private:
	struct Entry
	{
		std::string name;
		uint32_t crc, packed, size, at;
		uint16_t method;
	};
	static void Two(std::string& to, uint32_t v)
	{
		to += static_cast<char>(v & 255u);
		to += static_cast<char>(v >> 8u & 255u);
	}
	static void Four(std::string& to, uint32_t v)
	{
		Two(to, v & 0xFFFFu);
		Two(to, v >> 16u);
	}
	static void Shared(std::string& to, const Entry& e) // of both headers
	{
		Two(to, 20u);
		Two(to, 0x0800u); // names in UTF-8
		Two(to, e.method);
		Two(to, 0u); // midnight of 1/1/1980: when it was is in the report
		Two(to, 0x0021u);
		Four(to, e.crc);
		Four(to, e.packed);
		Four(to, e.size);
		Two(to, static_cast<uint32_t>(e.name.size()));
	}

	std::string bytes;
	std::vector<Entry> entries;
};

} // namespace xemfg_report
