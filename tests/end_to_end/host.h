#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What the mod's dll has around it in a game: OptiScaler's plugin API and NGX's parameters, for the tests here

#include "../../src/NGX.h"
#include "../../src/optiscaler_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

// ---- The settings and the menu, which OptiScaler has in a game ------------------------------------------------------------------------------

struct OptiPlugin
{
	std::map<std::string, std::string> settings;
	std::set<std::string> fixed; // that a button of the menu doesn't change, as in the standalone
	std::string press;           // a button that is pressed once
	std::map<std::string, int32_t> pick; // what is picked once in a list, by the list's name
	OptiDrawTabFn draw = nullptr;
	void* user = nullptr;
	std::vector<std::string> shown; // what the tab says, a line for each widget. What is beside another one is on its line
	bool beside = false;
	OptiGetProcFn provider[7]{}; // by OptiProviderKind, the last one
	std::map<std::string, OptiGetProcFn> named; // and each by its name
};

inline OptiPlugin gPlugin;

inline std::string Lower(std::string s)
{
	for (char& c : s) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c;
	return s;
}
inline const std::string* Setting(const char* key)
{
	const auto it = gPlugin.settings.find(Lower(key ? key : ""));
	return it == gPlugin.settings.end() ? nullptr : &it->second;
}
inline void Show(const char* text)
{
	if (gPlugin.beside && !gPlugin.shown.empty()) gPlugin.shown.back() += std::string(" | ") + (text ? text : "");
	else gPlugin.shown.push_back(text ? text : "");
	gPlugin.beside = false;
}

inline OptiPluginApi MakeApi()
{
	OptiPluginApi a{};
	a.size = sizeof(a);
	a.version = OPTI_PLUGIN_API_VERSION;
	a.RegisterTab = [](OptiPlugin* p, const char*, const char*, OptiDrawTabFn draw, void* user) { if (!p->draw) { p->draw = draw; p->user = user; } return true; };
	a.Section = [](const char* t) { Show(t); };
	a.Separator = [] {};
	a.SameLine = [] { gPlugin.beside = true; };
	a.Spacing = [] {};
	a.Disabled = [](bool) {};
	a.ItemTooltip = [](const char*) {};
	a.ItemDeactivatedAfterEdit = [] { return false; };
	a.Text = [](const char* t) { Show(t); };
	a.TextDisabled = [](const char* t) { Show(t); };
	a.TextColored = [](float, float, float, float, const char* t) { Show(t); };
	a.Button = [](const char* t) {
		if (t && !gPlugin.press.empty() && gPlugin.press == t) { gPlugin.press.clear(); return true; }
		return t && t[0] == '>' && std::strstr(t, "##grp_") != nullptr; // opens what is folded up
	};
	a.Checkbox = [](const char* t, bool* v) {
		const bool pressed = t && !gPlugin.press.empty() && gPlugin.press == t;
		if (pressed) { gPlugin.press.clear(); *v = !*v; }
		Show(((*v ? "[x] " : "[ ] ") + std::string(t)).c_str());
		return pressed;
	};
	a.SliderFloat = [](const char*, float*, float, float, const char*) { return false; };
	a.SliderInt = [](const char*, int32_t*, int32_t, int32_t, const char*) { return false; };
	a.Combo = [](const char* t, int32_t* v, const char* const* items, int32_t n, const bool*) {
		const auto picked = gPlugin.pick.find(t ? t : "");
		const bool now = picked != gPlugin.pick.end() && picked->second >= 0 && picked->second < n;
		if (now) { *v = picked->second; gPlugin.pick.erase(picked); }
		Show((std::string(t) + ": " + (*v >= 0 && *v < n ? items[*v] : "?")).c_str());
		return now;
	};
	a.InputText = [](const char*, char*, size_t) { return false; };
	a.ColorEdit = [](const char*, float*, bool) { return false; };
	a.IsMenuOpen = [] { return true; };
	a.GetBool = [](OptiPlugin*, const char* key, bool fallback) { const auto* v = Setting(key); return v ? *v == "1" || *v == "true" : fallback; };
	a.GetInt = [](OptiPlugin*, const char* key, int32_t fallback) { const auto* v = Setting(key); return v ? static_cast<int32_t>(std::atoi(v->c_str())) : fallback; };
	a.GetFloat = [](OptiPlugin*, const char* key, float fallback) { const auto* v = Setting(key); return v ? static_cast<float>(std::atof(v->c_str())) : fallback; };
	a.GetString = [](OptiPlugin*, const char* key, char* out, size_t bytes, const char* fallback) {
		const auto* v = Setting(key);
		if (out && bytes) std::snprintf(out, bytes, "%s", v ? v->c_str() : fallback ? fallback : "");
		return v != nullptr;
	};
	a.SetBool = [](OptiPlugin*, const char* key, bool v) { if (!gPlugin.fixed.count(Lower(key))) gPlugin.settings[Lower(key)] = v ? "true" : "false"; };
	a.SetInt = [](OptiPlugin*, const char* key, int32_t v) { if (!gPlugin.fixed.count(Lower(key))) gPlugin.settings[Lower(key)] = std::to_string(v); };
	a.SetFloat = [](OptiPlugin*, const char* key, float v) { gPlugin.settings[Lower(key)] = std::to_string(v); };
	a.SetString = [](OptiPlugin*, const char* key, const char* v) { gPlugin.settings[Lower(key)] = v ? v : ""; };
	a.ResetValue = [](OptiPlugin*, const char* key) { if (!gPlugin.fixed.count(Lower(key))) gPlugin.settings.erase(Lower(key)); };
	a.SaveSettings = [](OptiPlugin*) { return true; };
	a.Log = [](OptiPlugin*, OptiLogLevel, const char*) {};
	a.RegisterProvider = [](OptiPlugin* p, const char* name, OptiProviderKind kind, OptiGetProcFn get, void*) { p->provider[kind] = p->named[name] = get; return true; };
	return a;
}

// ---- NGX's parameters, as the standalone's (GeneratorXeFg.cpp) -----------------------------------------------------------------------------

class Parameters final : public NGXParameter
{
public:
	void Set(const char* n, unsigned long long v) override { Number(n, static_cast<double>(v), v); }
	void Set(const char* n, float v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, double v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, unsigned int v) override { Number(n, v, v); }
	void Set(const char* n, int v) override { Number(n, v, static_cast<unsigned long long>(static_cast<long long>(v))); }
	void Set(const char* n, ID3D11Resource* v) override { values[n] = { 0.0, 0u, v, true }; }
	void Set(const char* n, ID3D12Resource* v) override { values[n] = { 0.0, 0u, v, true }; }
	void Set(const char* n, void* v) override { values[n] = { 0.0, 0u, v, true }; }
	NGXResult Get(const char* n, unsigned long long* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, float* v) const override { return Real(n, v); }
	NGXResult Get(const char* n, double* v) const override { return Real(n, v); }
	NGXResult Get(const char* n, unsigned int* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, int* v) const override { return Whole(n, v); }
	NGXResult Get(const char* n, ID3D11Resource** v) const override { return Object(n, v); }
	NGXResult Get(const char* n, ID3D12Resource** v) const override { return Object(n, v); }
	NGXResult Get(const char* n, void** v) const override { return Object(n, v); }
	void Reset() override { values.clear(); }

private:
	struct Value
	{
		double real = 0.0;
		unsigned long long whole = 0u;
		void* object = nullptr;
		bool isObject = false;
	};
	void Number(const char* n, double real, unsigned long long whole) { values[n] = { real, whole, nullptr, false }; }
	const Value* Find(const char* n) const { const auto it = values.find(n); return it == values.end() ? nullptr : &it->second; }
	template <class T> NGXResult Whole(const char* n, T* v) const
	{
		const Value* x = Find(n);
		if (!x || x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->whole);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Real(const char* n, T* v) const
	{
		const Value* x = Find(n);
		if (!x || x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T>(x->real);
		return NGX_SUCCESS;
	}
	template <class T> NGXResult Object(const char* n, T** v) const
	{
		const Value* x = Find(n);
		if (!x || !x->isObject) return NGX_FAIL_INVALID_PARAMETER;
		*v = static_cast<T*>(x->object);
		return NGX_SUCCESS;
	}
	std::unordered_map<std::string, Value> values;
};
