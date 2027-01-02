#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Dear ImGui with the menu's language in between, for the standalone menu. Menu.cpp calls this ImGui, so a new line there is looked up in the
// language's file (../MenuLanguage.h) without doing anything for it. A name that isn't here is Dear ImGui's own.

#include "../MenuLanguage.h"
#include "../../third_party/imgui/imgui.h"

#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

namespace xemfg_standalone
{
namespace menu_words
{
using namespace ::ImGui;

// The text with its numbers in it: that is what is looked up, so a translation has no printf conversions in it
inline std::string Put(const char* format, va_list args) IM_FMTLIST(1);
inline std::string Put(const char* format, va_list args)
{
	va_list again;
	va_copy(again, args);
	const int n = std::vsnprintf(nullptr, 0u, format, again);
	va_end(again);
	std::string all(n > 0 ? static_cast<size_t>(n) : 0u, '\0');
	if (n > 0)
		std::vsnprintf(all.data(), all.size() + 1u, format, args);
	return menu_language::Words(all);
}

inline void Text(const char* format, ...) IM_FMTARGS(1);
inline void Text(const char* format, ...)
{
	va_list args;
	va_start(args, format);
	::ImGui::TextUnformatted(Put(format, args).c_str());
	va_end(args);
}
inline void TextDisabled(const char* format, ...) IM_FMTARGS(1);
inline void TextDisabled(const char* format, ...)
{
	va_list args;
	va_start(args, format);
	::ImGui::TextDisabled("%s", Put(format, args).c_str());
	va_end(args);
}
inline void TextColored(const ImVec4& color, const char* format, ...) IM_FMTARGS(2);
inline void TextColored(const ImVec4& color, const char* format, ...)
{
	va_list args;
	va_start(args, format);
	::ImGui::TextColored(color, "%s", Put(format, args).c_str());
	va_end(args);
}
inline void SetTooltip(const char* format, ...) IM_FMTARGS(1);
inline void SetTooltip(const char* format, ...)
{
	va_list args;
	va_start(args, format);
	::ImGui::SetTooltip("%s", Put(format, args).c_str());
	va_end(args);
}
inline void TextUnformatted(const char* text) { ::ImGui::TextUnformatted(menu_language::Words(text).c_str()); }
inline void SeparatorText(const char* text) { ::ImGui::SeparatorText(menu_language::Words(text).c_str()); }

inline bool Button(const char* label) { return ::ImGui::Button(menu_language::Label(label).c_str()); }
inline bool Checkbox(const char* label, bool* value) { return ::ImGui::Checkbox(menu_language::Label(label).c_str(), value); }
inline bool BeginTabItem(const char* label) { return ::ImGui::BeginTabItem(menu_language::Label(label).c_str()); }
inline bool SliderInt(const char* label, int* value, int min, int max, const char* format = "%d", ImGuiSliderFlags flags = 0)
{
	return ::ImGui::SliderInt(menu_language::Label(label).c_str(), value, min, max, menu_language::SliderFormat(format).c_str(), flags);
}
inline bool SliderFloat(const char* label, float* value, float min, float max, const char* format = "%.3f", ImGuiSliderFlags flags = 0)
{
	return ::ImGui::SliderFloat(menu_language::Label(label).c_str(), value, min, max, menu_language::SliderFormat(format).c_str(), flags);
}

// "One\0Two\0"
inline bool Combo(const char* label, int* current, const char* items)
{
	std::string own;
	for (const char* item = items; *item != '\0'; item += std::char_traits<char>::length(item) + 1u)
		own.append(menu_language::Words(item)).push_back('\0');
	return ::ImGui::Combo(menu_language::Label(label).c_str(), current, own.c_str()); // and one more \0 of c_str's
}
inline bool Combo(const char* label, int* current, const char* (*name)(void*, int), void* user, int count)
{
	std::string own;
	for (int i = 0; i < count; ++i)
		own.append(menu_language::Words(name(user, i))).push_back('\0');
	return ::ImGui::Combo(menu_language::Label(label).c_str(), current, own.c_str());
}
} // namespace menu_words
} // namespace xemfg_standalone
