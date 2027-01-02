#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// OptiScaler's plugin API with the menu's language in between: what the mod's tab draws through it is looked up in MenuLanguage.h first. The tab
// is written in English as if there were nothing else, and a new line in it is looked up as well.

#include "MenuLanguage.h"
#include "optiscaler_plugin.h"

#include <cstring>
#include <string>
#include <vector>

namespace menu_language
{

inline const OptiPluginApi* gUntranslated = nullptr;

// Lasts as long as the process, as the one it is made of does
inline const OptiPluginApi* Translated(const OptiPluginApi* api) noexcept
{
	static OptiPluginApi own{};
	gUntranslated = api;
	// An older OptiScaler's is shorter, a newer one's has more that this header doesn't know
	const size_t bytes = (std::min)(static_cast<size_t>(api->size), sizeof(own));
	own = {};
	std::memcpy(&own, api, bytes);
	own.size = static_cast<uint32_t>(bytes);

	if (own.Section)
		own.Section = [](const char* title) { gUntranslated->Section(title ? Words(title).c_str() : title); };
	if (own.ItemTooltip)
		own.ItemTooltip = [](const char* text) { gUntranslated->ItemTooltip(text ? Words(text).c_str() : text); };
	if (own.Text)
		own.Text = [](const char* text) { gUntranslated->Text(text ? Words(text).c_str() : text); };
	if (own.TextDisabled)
		own.TextDisabled = [](const char* text) { gUntranslated->TextDisabled(text ? Words(text).c_str() : text); };
	if (own.TextColored)
		own.TextColored = [](float r, float g, float b, float a, const char* text) { gUntranslated->TextColored(r, g, b, a, text ? Words(text).c_str() : text); };
	if (own.Button)
		own.Button = [](const char* label) { return gUntranslated->Button(label ? Label(label).c_str() : label); };
	if (own.Checkbox)
		own.Checkbox = [](const char* label, bool* value) { return gUntranslated->Checkbox(label ? Label(label).c_str() : label, value); };
	if (own.SliderFloat)
		own.SliderFloat = [](const char* label, float* value, float min, float max, const char* format) {
			return gUntranslated->SliderFloat(label ? Label(label).c_str() : label, value, min, max, format ? SliderFormat(format).c_str() : format);
		};
	if (own.SliderInt)
		own.SliderInt = [](const char* label, int32_t* value, int32_t min, int32_t max, const char* format) {
			return gUntranslated->SliderInt(label ? Label(label).c_str() : label, value, min, max, format ? SliderFormat(format).c_str() : format);
		};
	if (own.Combo)
		own.Combo = [](const char* label, int32_t* current, const char* const* items, int32_t count, const bool* disabled) {
			if (!gState.on || !label || !items)
				return gUntranslated->Combo(label, current, items, count, disabled);
			std::vector<std::string> words;
			std::vector<const char*> shown;
			for (int32_t i = 0; i < count; ++i)
				words.push_back(items[i] ? Words(items[i]) : std::string());
			for (int32_t i = 0; i < count; ++i)
				shown.push_back(items[i] ? words[static_cast<size_t>(i)].c_str() : nullptr);
			return gUntranslated->Combo(Label(label).c_str(), current, shown.data(), count, disabled);
		};
	if (own.InputText)
		own.InputText = [](const char* label, char* buffer, size_t bytesOfIt) { return gUntranslated->InputText(label ? Label(label).c_str() : label, buffer, bytesOfIt); };
	if (own.ColorEdit)
		own.ColorEdit = [](const char* label, float* rgba, bool alpha) { return gUntranslated->ColorEdit(label ? Label(label).c_str() : label, rgba, alpha); };
	return &own;
}

} // namespace menu_language
