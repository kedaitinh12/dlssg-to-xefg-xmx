#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What Windows' System log says of the display driver: that it stopped answering and was started again, or the error numbers that NVIDIA's and AMD's write there.
// A game that hangs the graphics card often ends before this mod can write a line, and a tester has to be asked for what the event viewer shows. So the mod looks
// by itself, when the card is lost and once at the start of a session for the last half hour.
//
// After Tequila's system/event_log.rs (GPL-3.0-or-later). It asks Windows' event log service: never under the loader lock.

#include <Windows.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace DriverEvents
{

constexpr uint64_t kJustNow = 15'000u, kBefore = 30u * 60'000u; // ms

// What is asked of the log: who wrote it, and how long ago at most
inline std::wstring Query(const std::vector<std::wstring>& providers, uint64_t windowMs)
{
	std::wstring who;
	for (const std::wstring& name : providers)
		who += (who.empty() ? L"@Name='" : L" or @Name='") + name + L"'";
	return L"*[System[Provider[" + who + L"] and TimeCreated[timediff(@SystemTime) <= " + std::to_wstring(windowMs) + L"]]]";
}

// The first <tag> in xml: its attributes and what is in it. rest: what follows it. False: there is none
inline bool Element(std::string_view xml, std::string_view tag, std::string_view& attributes, std::string_view& body, std::string_view& rest)
{
	const std::string open = "<" + std::string(tag), close = "</" + std::string(tag) + ">";
	for (size_t at = xml.find(open); at != std::string_view::npos; at = xml.find(open, at + 1u))
	{
		const size_t from = at + open.size();
		if (from >= xml.size() || (xml[from] != '>' && xml[from] != '/' && xml[from] != ' ')) // a longer name that begins like this one
			continue;
		const size_t end = xml.find('>', from);
		if (end == std::string_view::npos)
			return false;
		attributes = xml.substr(from, end - from);
		rest = xml.substr(end + 1u);
		body = {};
		if (attributes.ends_with('/'))
		{
			attributes.remove_suffix(1u);
			return true;
		}
		const size_t last = rest.find(close);
		if (last == std::string_view::npos)
			return false;
		body = rest.substr(0u, last);
		rest = rest.substr(last + close.size());
		return true;
	}
	return false;
}

inline std::string_view Attribute(std::string_view attributes, std::string_view name)
{
	const std::string key = " " + std::string(name) + "=";
	const size_t at = attributes.find(key);
	if (at == std::string_view::npos || at + key.size() >= attributes.size())
		return {};
	const char quote = attributes[at + key.size()];
	const size_t from = at + key.size() + 1u, end = attributes.find(quote, from);
	return (quote == '\'' || quote == '"') && end != std::string_view::npos ? attributes.substr(from, end - from) : std::string_view{};
}

// An event's XML as one line: when (UTC), who, its number and what it says. The computer's and the user's names are left out
inline std::string Line(std::string_view xml)
{
	std::string_view attributes, body, rest;
	const auto said = [&](std::string_view tag, std::string_view name) -> std::string {
		if (!Element(xml, tag, attributes, body, rest))
			return "?";
		const std::string_view found = name.empty() ? body : Attribute(attributes, name);
		return found.empty() ? std::string("?") : std::string(found);
	};
	const std::string when = said("TimeCreated", "SystemTime"), who = said("Provider", "Name"), number = said("EventID", {});
	std::string line = when.substr(0u, 19u) + " UTC, " + who + " " + number;
	if (who == "Display" && number == "4101")
		line += " (the driver stopped answering, and Windows started it again)";
	std::string_view data;
	const char* between = ": ";
	if (Element(xml, "EventData", attributes, data, rest))
		while (Element(data, "Data", attributes, body, rest))
		{
			if (!body.empty())
			{
				line += between + std::string(body);
				between = "; ";
			}
			data = rest;
		}
	static constexpr struct
	{
		std::string_view from, to;
	} kEntities[] = { { "&lt;", "<" }, { "&gt;", ">" }, { "&quot;", "\"" }, { "&apos;", "'" }, { "&#13;", " " }, { "&#10;", " " }, { "&amp;", "&" } };
	for (const auto& e : kEntities)
		for (size_t at = line.find(e.from); at != std::string::npos; at = line.find(e.from, at + e.to.size()))
			line.replace(at, e.from.size(), e.to);
	for (char& c : line)
		if (static_cast<unsigned char>(c) < 0x20u)
			c = ' ';
	if (line.size() > 400u)
	{
		size_t end = 400u;
		while ((static_cast<unsigned char>(line[end]) & 0xC0u) == 0x80u) // not within a letter
			--end;
		line.resize(end);
	}
	return line;
}

// The newest ones first, at most this many. Empty where there are none, or Windows doesn't say (Wine)
inline std::vector<std::string> Recent(uint64_t windowMs, size_t most = 8u,
	const std::vector<std::wstring>& providers = { L"Display", L"nvlddmkm", L"amdwddmg", L"amdkmdag", L"igfxn", L"igfxnd", L"igfxCUIService2.0.0.0" }) noexcept
{
	using Handle = void*;
	using QueryFn = Handle(WINAPI*)(Handle, const wchar_t*, const wchar_t*, DWORD);
	using NextFn = BOOL(WINAPI*)(Handle, DWORD, Handle*, DWORD, DWORD, DWORD*);
	using RenderFn = BOOL(WINAPI*)(Handle, Handle, DWORD, DWORD, void*, DWORD*, DWORD*);
	using CloseFn = BOOL(WINAPI*)(Handle);
	constexpr DWORD kChannel = 0x1u, kNewestFirst = 0x200u, kXml = 1u, kWait = 250u; // winevt.h
	std::vector<std::string> lines;
	try
	{
		const HMODULE dll = LoadLibraryExW(L"wevtapi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); // it stays loaded
		const auto get = [&](const char* name) { return dll ? reinterpret_cast<void*>(GetProcAddress(dll, name)) : nullptr; };
		const auto query = reinterpret_cast<QueryFn>(get("EvtQuery"));
		const auto next = reinterpret_cast<NextFn>(get("EvtNext"));
		const auto render = reinterpret_cast<RenderFn>(get("EvtRender"));
		const auto close = reinterpret_cast<CloseFn>(get("EvtClose"));
		if (!query || !next || !render || !close)
			return lines;
		const Handle found = query(nullptr, L"System", Query(providers, windowMs).c_str(), kChannel | kNewestFirst);
		if (!found)
			return lines;
		Handle event = nullptr;
		DWORD got = 0u;
		std::vector<wchar_t> text;
		while (lines.size() < most && next(found, 1u, &event, kWait, 0u, &got) && got == 1u)
		{
			DWORD bytes = 0u, values = 0u;
			render(nullptr, event, kXml, 0u, nullptr, &bytes, &values);
			if (bytes != 0u && bytes <= 64u * 1024u)
			{
				text.assign(bytes / sizeof(wchar_t) + 1u, L'\0');
				if (render(nullptr, event, kXml, bytes, text.data(), &bytes, &values))
				{
					const int size = WideCharToMultiByte(CP_UTF8, 0, text.data(), -1, nullptr, 0, nullptr, nullptr);
					std::string xml(static_cast<size_t>(size > 0 ? size : 1), '\0');
					WideCharToMultiByte(CP_UTF8, 0, text.data(), -1, xml.data(), size, nullptr, nullptr);
					xml.resize(xml.find('\0') == std::string::npos ? xml.size() : xml.find('\0'));
					lines.push_back(Line(xml));
				}
			}
			close(event);
		}
		close(found);
	}
	catch (...) // no memory: what there is will do
	{
	}
	return lines;
}

} // namespace DriverEvents
