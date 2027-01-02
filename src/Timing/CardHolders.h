#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Asks Windows which other programs have how much of a graphics card's memory (HolderPolicy.h), by the counters that the Task Manager goes by. The names are shown to the player and
// nowhere else: a log goes to others.

#include "HolderPolicy.h"

#include <Windows.h>

namespace xefg_card
{
// While the game lacks memory, as often as it likes: a thread of its own looks once a minute. game: its process, 0: this one. Neither that one nor this is named, nor Windows' own.
// say: for the log, on that thread and the first time alone, how many programs there are and what they have together
using SayHolders = void (*)(size_t programs, double mb);
void AskForHolders(const LUID& card, uint32_t game = 0u, SayHolders say = nullptr) noexcept;
// HolderList::Text of the last look. Empty: none was found, or that was a while ago
std::string HoldersText() noexcept;
} // namespace xefg_card
