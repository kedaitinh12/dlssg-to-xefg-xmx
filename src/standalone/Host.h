#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone host: see Protocol.h.

#include "Protocol.h"

#include <Windows.h>

#include <cstdint>

namespace xemfg_standalone
{

struct HostStart
{
	uint32_t bytes = 0u; // sizeof(HostStart)
	Block* block = nullptr;
	HANDLE wake = nullptr;        // auto-reset: the front has something for the host
	HANDLE game = nullptr;        // the game's process, to give it handles. Null: the host is in it
	const wchar_t* ini = nullptr; // full path of XeMFG-Standalone.ini
};

using HostLogFn = void (*)(const char* level, const char* text) noexcept;

// Runs until block->stop or the game's end. False when nothing was ever shown because of an error (block->reason)
bool RunHost(const HostStart& start, HostLogFn log) noexcept;

} // namespace xemfg_standalone
