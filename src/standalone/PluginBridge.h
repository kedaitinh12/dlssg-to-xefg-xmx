#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// This mod's settings and its tab without OptiScaler: the calls of OptiScaler's plugin API (src/optiscaler_plugin.h), on the section
// [XeMFG XMX] of XeMFG-Standalone.ini and on Dear ImGui. So the standalone menu has what the tab in OptiScaler has, from the same code.

namespace xemfg_standalone
{

bool StartPluginBridge(const wchar_t* ini) noexcept; // OptiPluginInit, once per process
bool DrawPluginTabs() noexcept;                      // tab items, inside an ImGui tab bar. False: there are none
void SavePluginSettings() noexcept;                  // when something was changed

} // namespace xemfg_standalone
