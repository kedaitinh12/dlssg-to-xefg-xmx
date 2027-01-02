// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
//
// The menu's "Make a report": one zip for a tester to send, beside the log. What the menu says, the graphics cards with their drivers, the environment variables that
// count, the version and the SHA-256 of what is loaded and of this mod's files, the logs of this start and of the one before, the ini, OptiScaler's log, and the
// dumps that this mod wrote. What it was made by and what stayed out of it, and why, is in its report.txt.
//
// The names of the player and of the computer are taken out of all texts and written over in the dumps (ReportPolicy.h). A dump has the stacks of the game's
// threads, in which something else of the player's may lie: that can't be told, so the menu and the report say it. OptiScaler's own dumps have all of the game's
// variables, a hundred times as much: they are only named.
//
// Files are read and written by a thread of its own, and only at the press of the button.

#include <string>

namespace report
{
	void Start(std::string menu); // what the menu says of the mod's state, in lines
	bool Busy();

	// For the menu: what it's doing, or what became of the last one, and where that is. Both empty before the first
	std::string Status();
	std::string File();
}
