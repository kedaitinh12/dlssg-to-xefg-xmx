#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// How the scene feed knows a game's interface by the order of its draws, over the command lists of one picture (layers::Sequence and layers::Between).
// Included by standalone_test.cpp, without a graphics card
#include "../../third_party/scene_feed/scene_feed/layer_policy.h"

inline bool LayersAreKnown()
{
	using namespace scene_feed::layers;
	using What = Between::What;
	constexpr uintptr_t kPicture = 7u, kOther = 9u;
	// One list: s a full-screen pass, u interface, x something else, S a full-screen pass over another picture. What is kept is kept
	const auto list = [](const char* draws, bool room = true) {
		Sequence s;
		bool first = true;
		for (const char* d = draws; *d; ++d, first = false)
		{
			const Step step = *d == 's' ? s.Observe(kPicture, Draw::Opaque, 3u, 1u, first) : *d == 'S' ? s.Observe(kOther, Draw::Opaque, 3u, 1u, first) :
				*d == 'u' ? s.Observe(kPicture, Draw::Alpha, 6u, 1u, first) : s.Observe(kPicture, Draw::Opaque, 300u, 1u, first);
			if (step == Step::Save)
				s.saved = room;
		}
		return s;
	};
	const auto picture = [&](std::initializer_list<const char*> lists) {
		Between b;
		std::string all;
		for (const char* const l : lists)
		{
			const What w = b.List(list(l));
			all += w == What::Take ? 'T' : w == What::Keep ? 'K' : '-';
		}
		return all;
	};
	Between full;
	full.List(list("s"));
	const bool noRoom = full.List(list("u", false)) == What::Nothing && full.List(list("u")) == What::Nothing;
	Proof proof;
	bool usual = false, across = false;
	uint64_t frame = 1u;
	for (; frame <= 5u; ++frame) // the first one has nothing before it
		proof.Count(500u, frame > 1u ? 500u : 0u, frame > 1u ? 500u : 0u, 4000u, frame);
	usual = proof.Ready(5u) && !proof.Ready(5u, Proof::kAcross);
	for (; frame <= 16u; ++frame)
		proof.Count(500u, 500u, 500u, 4000u, frame);
	across = proof.Ready(16u, Proof::kAcross);
	proof.Count(8000u, 500u, 500u, 0u, frame); // most of it differs: another scene
	return picture({ "suuu" }) == "T" &&                 // all on one list, as before
		picture({ "s", "uuu" }) == "-T" &&               // the interface on a list of its own
		picture({ "s", "uu", "u", "uuu" }) == "-TKK" &&  // on several
		picture({ "su", "uu" }) == "TK" &&               // begun on the scene's
		picture({ "uuu" }) == "-" &&                     // the scene isn't known
		picture({ "s", "uu", "x", "uu" }) == "-T--" &&   // something else came over it
		picture({ "s", "ux", "uu" }) == "---" && picture({ "x", "uu" }) == "--" && picture({ "S", "uu" }) == "--" &&
		picture({ "s", "uu", "s", "u" }) == "-T-T" &&    // the last scene counts
		noRoom && usual && across && !proof.Ready(frame, Proof::kAcross) && !proof.Ready(frame);
}
