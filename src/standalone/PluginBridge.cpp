// SPDX-License-Identifier: GPL-3.0-or-later
#include "PluginBridge.h"

#include "../Log.h"
#include "../MenuLanguage.h"
#include "../loader/EarlyLoaderCore.h"
#include "../optiscaler_plugin.h"
#include "../../third_party/imgui/imgui.h"

#include <Windows.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

struct OptiPlugin
{
	std::mutex mutex;
	std::wstring ini;
	EarlyLoader::IniSectionValues values;
	std::map<std::string, std::string> changed; // by the key as it's written. An empty value removes it
	struct Tab
	{
		std::string name, description;
		OptiDrawTabFn draw = nullptr;
		void* user = nullptr;
	};
	std::vector<Tab> tabs;
};

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* api, OptiPlugin* plugin);

namespace xemfg_standalone
{
namespace
{
constexpr const char* kSection = "XeMFG XMX";

// The host has a queue and a swap chain of its own, so what the mod does about a game's or OptiScaler's stays out
struct Fixed
{
	const char* key;
	const char* value;
};
constexpr Fixed kFixed[] = {
	{ "overlap", "0" },
	{ "vulkanhooks", "false" },
	{ "xefghostmode", "1" },
};

OptiPlugin gPlugin;
thread_local bool tDrawing = false, tDisabled = false, tSection = false;

std::string Lower(const char* key)
{
	std::string s(key ? key : "");
	std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c + 32 : c); });
	return s;
}

void Store(const char* key, const std::string& value)
{
	if (!key || !*key)
		return;
	std::scoped_lock lock(gPlugin.mutex);
	const std::string lower = Lower(key);
	for (const Fixed& f : kFixed)
		if (lower == f.key)
			return;
	if (value.empty())
		gPlugin.values.entries.erase(lower);
	else
		gPlugin.values.entries[lower] = value;
	gPlugin.changed[key] = value;
}

std::string Shown(const char* text) { return text ? text : ""; }

// ---- The API ---------------------------------------------------------------------------------------------------------------------------

bool RegisterTab(OptiPlugin* plugin, const char* name, const char* description, OptiDrawTabFn draw, void* user)
{
	if (plugin != &gPlugin || !name || !draw)
		return false;
	std::scoped_lock lock(gPlugin.mutex);
	gPlugin.tabs.push_back({ name, Shown(description), draw, user });
	return true;
}
void EndDisabled()
{
	if (tDisabled)
		ImGui::EndDisabled();
	tDisabled = false;
}
void Section(const char* title)
{
	if (!tDrawing)
		return;
	EndDisabled();
	if (tSection)
		ImGui::Spacing();
	tSection = true;
	ImGui::SeparatorText(Shown(title).c_str());
}
void Separator()
{
	if (tDrawing)
		ImGui::Separator();
}
void SameLine()
{
	if (tDrawing)
		ImGui::SameLine();
}
void Spacing()
{
	if (tDrawing)
		ImGui::Spacing();
}
void Disabled(bool disabled)
{
	if (!tDrawing || disabled == tDisabled)
		return;
	if (disabled)
		ImGui::BeginDisabled();
	else
		ImGui::EndDisabled();
	tDisabled = disabled;
}
void ItemTooltip(const char* text)
{
	if (tDrawing && text && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
		ImGui::SetTooltip("%s", text);
}
bool ItemDeactivatedAfterEdit() { return tDrawing && ImGui::IsItemDeactivatedAfterEdit(); }
void Text(const char* text)
{
	if (tDrawing && text)
		ImGui::TextWrapped("%s", text);
}
void TextDisabled(const char* text)
{
	if (!tDrawing || !text)
		return;
	ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
	ImGui::TextWrapped("%s", text);
	ImGui::PopStyleColor();
}
void TextColored(float r, float g, float b, float a, const char* text)
{
	if (!tDrawing || !text)
		return;
	ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(r, g, b, a));
	ImGui::TextWrapped("%s", text);
	ImGui::PopStyleColor();
}
bool Button(const char* label) { return tDrawing && label && ImGui::Button(label); }
bool Checkbox(const char* label, bool* value) { return tDrawing && label && value && ImGui::Checkbox(label, value); }
bool SliderFloat(const char* label, float* value, float min, float max, const char* format)
{
	return tDrawing && label && value && ImGui::SliderFloat(label, value, min, max, format ? format : "%.3f", ImGuiSliderFlags_AlwaysClamp);
}
bool SliderInt(const char* label, int32_t* value, int32_t min, int32_t max, const char* format)
{
	return tDrawing && label && value && ImGui::SliderInt(label, value, min, max, format ? format : "%d", ImGuiSliderFlags_AlwaysClamp);
}
bool Combo(const char* label, int32_t* current, const char* const* items, int32_t count, const bool* disabled)
{
	if (!tDrawing || !label || !current || !items)
		return false;
	bool changed = false;
	if (ImGui::BeginCombo(label, *current >= 0 && *current < count ? items[*current] : ""))
	{
		for (int32_t i = 0; i < count; ++i)
		{
			ImGui::PushID(i);
			if (ImGui::Selectable(items[i] ? items[i] : "", i == *current, disabled && disabled[i] ? ImGuiSelectableFlags_Disabled : 0) && i != *current)
			{
				*current = i;
				changed = true;
			}
			ImGui::PopID();
		}
		ImGui::EndCombo();
	}
	return changed;
}
bool InputText(const char* label, char* buffer, size_t bytes) { return tDrawing && label && buffer && bytes && ImGui::InputText(label, buffer, bytes); }
bool ColorEdit(const char* label, float* rgba, bool alpha)
{
	return tDrawing && label && rgba && ImGui::ColorEdit4(label, rgba, alpha ? 0 : ImGuiColorEditFlags_NoAlpha);
}
bool IsMenuOpen() { return tDrawing; }

bool GetBool(OptiPlugin*, const char* key, bool fallback)
{
	std::scoped_lock lock(gPlugin.mutex);
	bool v = fallback;
	return key && gPlugin.values.TryGetBool(key, v) ? v : fallback;
}
int32_t GetInt(OptiPlugin*, const char* key, int32_t fallback)
{
	std::scoped_lock lock(gPlugin.mutex);
	int32_t v = fallback;
	return key && gPlugin.values.TryGetInt(key, v) ? v : fallback;
}
float GetFloat(OptiPlugin*, const char* key, float fallback)
{
	std::scoped_lock lock(gPlugin.mutex);
	const auto it = gPlugin.values.entries.find(Lower(key));
	if (it == gPlugin.values.entries.end())
		return fallback;
	char* end = nullptr;
	const float v = std::strtof(it->second.c_str(), &end);
	return end != it->second.c_str() ? v : fallback;
}
bool GetString(OptiPlugin*, const char* key, char* buffer, size_t bytes, const char* fallback)
{
	if (!buffer || bytes == 0u)
		return false;
	std::scoped_lock lock(gPlugin.mutex);
	const auto it = gPlugin.values.entries.find(Lower(key));
	const bool found = it != gPlugin.values.entries.end();
	const std::string v = found ? it->second : Shown(fallback);
	const size_t n = (std::min)(v.size(), bytes - 1u);
	std::memcpy(buffer, v.data(), n);
	buffer[n] = '\0';
	return found;
}
void SetBool(OptiPlugin*, const char* key, bool value) { Store(key, value ? "true" : "false"); }
void SetInt(OptiPlugin*, const char* key, int32_t value) { Store(key, std::to_string(value)); }
void SetFloat(OptiPlugin*, const char* key, float value) { Store(key, std::to_string(value)); }
void SetString(OptiPlugin*, const char* key, const char* value) { Store(key, Shown(value)); }
void ResetValue(OptiPlugin*, const char* key) { Store(key, {}); }

std::wstring Wide(const std::string& s)
{
	const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
	std::wstring w(static_cast<size_t>((std::max)(n, 0)), L'\0');
	MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
	return w;
}

bool SaveSettings(OptiPlugin*)
{
	std::scoped_lock lock(gPlugin.mutex);
	bool ok = true;
	for (const auto& [key, value] : gPlugin.changed)
		ok = WritePrivateProfileStringW(Wide(kSection).c_str(), Wide(key).c_str(), value.empty() ? nullptr : Wide(value).c_str(), gPlugin.ini.c_str()) && ok;
	if (ok)
		gPlugin.changed.clear();
	return ok;
}
void LogLine(OptiPlugin*, OptiLogLevel, const char*) {} // the mod's own log has it

const OptiPluginApi kApi = [] {
	OptiPluginApi a{};
	a.size = sizeof(a);
	a.version = OPTI_PLUGIN_API_VERSION;
	a.RegisterTab = RegisterTab;
	a.Section = Section;
	a.Separator = Separator;
	a.SameLine = SameLine;
	a.Spacing = Spacing;
	a.Disabled = Disabled;
	a.ItemTooltip = ItemTooltip;
	a.ItemDeactivatedAfterEdit = ItemDeactivatedAfterEdit;
	a.Text = Text;
	a.TextDisabled = TextDisabled;
	a.TextColored = TextColored;
	a.Button = Button;
	a.Checkbox = Checkbox;
	a.SliderFloat = SliderFloat;
	a.SliderInt = SliderInt;
	a.Combo = Combo;
	a.InputText = InputText;
	a.ColorEdit = ColorEdit;
	a.IsMenuOpen = IsMenuOpen;
	a.GetBool = GetBool;
	a.GetInt = GetInt;
	a.GetFloat = GetFloat;
	a.GetString = GetString;
	a.SetBool = SetBool;
	a.SetInt = SetInt;
	a.SetFloat = SetFloat;
	a.SetString = SetString;
	a.ResetValue = ResetValue;
	a.SaveSettings = SaveSettings;
	a.Log = LogLine;
	return a;
}();
} // namespace

namespace
{
std::filesystem::path OwnFolder()
{
	HMODULE self = nullptr;
	GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, reinterpret_cast<LPCWSTR>(&gPlugin), &self);
	wchar_t path[32768]{};
	return GetModuleFileNameW(self, path, static_cast<DWORD>(std::size(path))) != 0u ? std::filesystem::path(path).parent_path() : std::filesystem::path();
}
} // namespace

bool StartPluginBridge(const wchar_t* ini) noexcept
{
	try
	{
		static std::once_flag once;
		static bool ok = false;
		std::call_once(once, [&] {
			gPlugin.ini = ini ? ini : L"";
			gPlugin.values = EarlyLoader::ParseIniSection(gPlugin.ini, kSection);
			for (const Fixed& f : kFixed)
				gPlugin.values.entries[f.key] = f.value;
			menu_language::Start(OwnFolder() / L"languages", gPlugin.values.entries.contains("language") ? gPlugin.values.entries["language"] : "", {});
			ok = OptiPluginInit(&kApi, &gPlugin);
		});
		return ok;
	}
	catch (...)
	{
		return false;
	}
}

bool DrawPluginTabs() noexcept
{
	bool any = false;
	for (const auto& tab : gPlugin.tabs) // registered in OptiPluginInit, not later
	{
		any = true;
		const bool open = ImGui::BeginTabItem(tab.name.c_str());
		if (!tab.description.empty() && ImGui::IsItemHovered())
			ImGui::SetTooltip("%s", tab.description.c_str());
		if (!open)
			continue;
		if (ImGui::BeginChild("tab"))
		{
			tDrawing = true;
			tDisabled = tSection = false;
			tab.draw(tab.user);
			EndDisabled();
			tDrawing = false;
		}
		ImGui::EndChild();
		ImGui::EndTabItem();
	}
	return any;
}

void KeepPluginSetting(const char* key, const std::string& value) noexcept
{
	try
	{
		Store(key, value);
	}
	catch (...)
	{
	}
}

void SavePluginSettings() noexcept
{
	try
	{
		bool pending = false;
		{
			std::scoped_lock lock(gPlugin.mutex);
			pending = !gPlugin.changed.empty();
		}
		if (pending && !SaveSettings(&gPlugin))
			Log::Write("warn", "standalone: XeMFG-Standalone.ini couldn't be written");
	}
	catch (...)
	{
	}
}

} // namespace xemfg_standalone
