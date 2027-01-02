// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/hudless/FindHudlessPolicy.h: what a draw is, which copy is the picture without interface, and when it's believed. Without a GPU
#include "hudless/FindHudlessPolicy.h"

#include <cstdio>
#include <memory>
#include <vector>

using namespace find_hudless;

namespace
{
int failed = 0;
void Check(const char* what, bool ok)
{
	std::printf("%-110s %s\n", what, ok ? "passed" : "FAILED");
	failed += !ok;
}

// Pictures of a game, and the mod's copies by their numbers
enum : Id { Back = 1u, Back2, Scene1, Light, Ui, Chain, Streamline };

void Put(Pictures& p, std::initializer_list<Note> notes)
{
	for (const Note& n : notes)
		p.Put(n);
}
constexpr Note Of(What what, Id picture, uint32_t copy = 0u) { return { what, copy, picture, 0u }; }
constexpr Note Copied(Id to, Id from) { return { What::Copied, 0u, to, from }; }

void Draws()
{
	constexpr Pipeline opaque{ true, false, false }, blended{ true, false, true }, deep{ true, true, false }, unknown{};
	Check("a triangle over the whole picture is the scene's", KindOf(opaque, { 3u, 1u, false, false, true }) == Draw::Scene);
	Check("blended with it, it's a wash", KindOf(blended, { 3u, 1u, false, false, true }) == Draw::Wash);
	Check("letters are interface", KindOf(blended, { 600u, 1u, false, false, true }) == Draw::Interface);
	Check("so is what covers a part, blended or not", KindOf(opaque, { 6u, 1u, false, false, false }) == Draw::Interface);
	Check("what is drawn by its depth is the scene's", KindOf(deep, { 30000u, 1u, false, true, true }) == Draw::Scene);
	Check("not without a depth buffer, where every pipeline asks for it by default", KindOf(deep, { 600u, 1u, false, false, true }) == Draw::Interface);
	Check("an unknown pipeline goes by what it draws", KindOf(unknown, { 3u, 1u, false, false, true }) == Draw::Scene &&
		KindOf(unknown, { 600u, 1u, false, false, true }) == Draw::Interface && KindOf(unknown, { 600u, 1u, false, true, true }) == Draw::Scene);
	Check("nothing drawn is nothing", KindOf(opaque, { 0u, 1u }) == Draw::Nothing && KindOf(opaque, { 3u, 0u }) == Draw::Nothing);
	Check("what the GPU counts is interface", KindOf(blended, { 0u, 0u, true, false, true }) == Draw::Interface);
}

void Order()
{
	{
		Pictures p;
		Put(p, { Of(What::Scene, Back), Of(What::Kept, Back, 7u), Of(What::Interface, Back), Of(What::Interface, Back) });
		Check("the copy from before the interface", p.Copy(Back, kOver) == 7u && p.Copy(Back, kOverWash) == 7u);
		Put(p, { Of(What::Kept, Back, 8u) });
		Check("a later list's copy, with some of it, doesn't count", p.Copy(Back, kOver) == 7u);
		Put(p, { Of(What::Scene, Back) });
		Check("once the scene is drawn again there's none", p.Copy(Back, kOver) == 0u);
	}
	{
		Pictures p;
		Put(p, { Of(What::Scene, Back), Of(What::Kept, Back, 1u), Of(What::Wash, Back), Of(What::Kept, Back, 2u), Of(What::Interface, Back) });
		Check("before a glow and after it", p.Copy(Back, kOver) == 1u && p.Copy(Back, kOverWash) == 2u);
	}
	{
		// The game draws into one of its own, which Streamline gets a copy of
		Pictures p;
		for (int frame = 0; frame < 3; ++frame)
		{
			Put(p, { Of(What::Scene, Chain), Of(What::Kept, Chain, 3u + static_cast<uint32_t>(frame)), Of(What::Interface, Chain), Copied(Back, Chain), Copied(Streamline, Back) });
			Check("through two copies", p.Copy(Streamline, kOver) == 3u + static_cast<uint32_t>(frame));
			p.Shown(Streamline);
		}
		Check("and they all count from then on", p.Chained(Streamline) && p.Chained(Back) && p.Chained(Chain) && !p.Chained(Scene1));
	}
	{
		// The interface comes from a texture of its own, in the draw that puts the scene into the back buffer
		Pictures p;
		for (int frame = 0; frame < 2; ++frame)
		{
			const Id back = frame ? Back2 : Back;
			Put(p, { Of(What::Scene, Light), Of(What::Finished, Light), Of(What::Scene, Scene1), Of(What::Finished, Scene1, 20u + static_cast<uint32_t>(frame)),
				Of(What::Scene, Ui), Of(What::Finished, Ui, 30u), Of(What::Scene, back), Of(What::Finished, back) });
			Check("the last two pictures before the back buffer", p.Copy(back, kSide) == 30u && p.Copy(back, kSide + 1u) == 20u + static_cast<uint32_t>(frame));
			Check("one that nobody copied", p.Copy(back, kSide + 2u) == 0u && p.Copy(back, kOver) == 0u);
			Put(p, { Of(What::Scene, Light), Of(What::Finished, Light, 99u) }); // the next frame's, already
			Check("the next frame's doesn't count", p.Copy(back, kSide) == 30u);
			p.Shown(back);
		}
		Check("which ones to copy the next time", p.Side(Ui, 0u) && p.Side(Scene1, 1u) && p.Side(Light, 2u) && !p.Side(Light, 0u) && !p.Side(Back, 0u));
		for (int frame = 0; frame < 40; ++frame)
			p.Shown(Back);
		Check("not those of long ago", !p.Side(Ui, 0u));
	}
	{
		// The interface is drawn into the scene's picture, which another draw puts into the back buffer
		Pictures p;
		Put(p, { Of(What::Scene, Scene1), Of(What::Kept, Scene1, 5u), Of(What::Interface, Scene1), Of(What::Finished, Scene1), Of(What::Scene, Back) });
		Check("what the last picture was before its interface", p.Copy(Back, kSide) == 5u);
		Put(p, { Of(What::Scene, Scene1), Of(What::Kept, Scene1, 6u), Of(What::Interface, Scene1), Of(What::Finished, Scene1, 7u), Of(What::Scene, Back2) });
		Check("not what it is at the end, which has the interface", p.Copy(Back2, kSide) == 6u);
	}
	{
		Pictures p;
		for (Id i = 100u; i < 300u; ++i)
			p.Put(Of(What::Finished, i, static_cast<uint32_t>(i)));
		p.Put(Of(What::Scene, Back));
		Check("many pictures", p.Copy(Back, kSide) == 299u && p.Copy(Back, kSide + 4u) == 295u);
	}
}

constexpr Counts Good{ 900u, 850u, 900u, 4000u }, Still{ 900u, 900u, 900u, 0u }, Other{ 8000u, 7000u, 8000u, 100u }, Same{ 0u, 0u, 0u, 5000u },
	Jumping{ 900u, 100u, 900u, 4000u };

void Believing()
{
	{
		Trial t;
		uint64_t frame = 0u;
		uint32_t until = 0u;
		while (!t.Sure() && until < 100u)
		{
			t.Shown(true);
			t.Compared(Good, ++frame, t.Source());
			++until;
		}
		Check("a good one is believed after as many frames as it takes", t.Source() == kOver && until <= Trial::kSure + 1u && until >= Trial::kSure);
		for (uint32_t i = 0u; i < Trial::kCovered - 1u; ++i) t.Compared(Other, ++frame, kOver);
		Check("a menu over everything doesn't change that", t.Sure());
		t.Compared(Other, ++frame, kOver);
		Check("but not forever", !t.Sure() && t.Source() == kOver);
	}
	{
		Trial t;
		for (uint64_t frame = 1u; frame < 2000u; ++frame) { t.Shown(true); t.Compared(Still, frame, t.Source()); }
		Check("while nothing moves it waits", !t.Sure() && t.Source() == kOver);
	}
	{
		Trial t;
		for (uint32_t i = 0u; i < Trial::kMissing; ++i) t.Shown(false);
		Check("a source without copies makes room for the next", t.Source() == kOverWash);
		uint64_t frame = 0u;
		for (uint32_t i = 0u; i < Trial::kWrong; ++i) { t.Shown(true); t.Compared(Other, ++frame, t.Source()); }
		Check("so does one that is another picture", t.Source() == kSide);
		for (uint32_t i = 0u; i < Trial::kWrong + 1u; ++i) { t.Shown(true); t.Compared(Jumping, ++frame, t.Source()); }
		Check("one whose difference doesn't stay", t.Source() == kSide + 1u);
		for (uint32_t i = 0u; i < Trial::kSame; ++i) { t.Shown(true); t.Compared(Same, ++frame, t.Source()); }
		Check("and one that is the shown picture", t.Source() == kSide + 2u);
		t.Compared(Good, ++frame, kSide + 1u);
		Check("what comes late for the one before doesn't count", t.Good() == 0u);
	}
	{
		Trial t;
		uint32_t frames = 0u;
		while (!t.Rests() && frames < 10000u) { t.Shown(false); ++frames; }
		Check("after the last of them it rests", frames == kSources * Trial::kMissing && t.Rounds() == 1u);
		for (uint32_t i = 0u; i < Trial::kRest; ++i) t.Shown(false);
		Check("and starts again", !t.Rests() && t.Source() == kOver);
	}
	{
		Trial t;
		uint64_t frame = 0u;
		for (uint32_t i = 0u; i < 20u; ++i) { t.Shown(true); t.Compared(Good, ++frame, kOver); }
		for (uint32_t i = 0u; i < Trial::kLost - 1u; ++i) t.Shown(false);
		Check("a believed one may be away for a while", t.Sure());
		t.Shown(false);
		Check("then it's looked for again", !t.Sure());
		t.Compared({ 50000u, 3u, 3u, 1u }, ++frame, kOver);
		t.Compared({ 10u, 30u, 3u, 1u }, ++frame, kOver);
		Check("numbers that can't be count as wrong", !t.Sure() && t.Good() == 0u);
	}
	{
		Trial t;
		uint64_t frame = 0u;
		for (uint32_t i = 0u; i < 20u; ++i) { t.Shown(true); t.Compared(Good, ++frame, kOver); }
		for (uint32_t i = 0u; i < Trial::kDoubts - 1u; ++i) t.Compared(Other, ++frame, kOver);
		Check("a few frames that are another picture are let pass", t.Sure() && !t.Doubts());
		t.Compared(Other, ++frame, kOver);
		Check("then it isn't used any more, but still believed", t.Sure() && t.Doubts());
		for (uint32_t i = 0u; i < Trial::kDoubts - 1u; ++i) t.Compared(Good, ++frame, kOver);
		t.Compared(Other, ++frame, kOver);
		Check("until it's right for some frames in a row", t.Doubts());
		for (uint32_t i = 0u; i < Trial::kDoubts; ++i) t.Compared(Same, ++frame, kOver);
		Check("and then it is used again", t.Sure() && !t.Doubts());
	}
}

// As the GPU counts on Direct3D, for Vulkan
void Reading()
{
	Check("half floats: 1", Places::Half(0x3c00u) == 1.0f);
	Check("-2, the largest, the smallest and nothing", Places::Half(0xc000u) == -2.0f && Places::Half(0x7bffu) == 65504.0f && Places::Half(1u) > 0.0f && Places::Half(0u) == 0.0f);
	Check("what isn't a number is nothing", Places::Half(0x7e00u) == 0.0f && Places::Half(0x7c00u) == 0.0f);

	auto places = std::make_unique<Places>();
	std::vector<uint16_t> bare(size_t{ kPlaces } * 4u, 0x3800u), shown = bare; // a half everywhere
	const auto draw = [&](uint32_t from, uint32_t count) {
		shown = bare;
		for (uint32_t i = from; i < from + count; ++i)
			shown[size_t{ i } * 4u] = 0x3c00u;
	};
	draw(0u, 100u);
	Counts c = places->Compare(bare.data(), shown.data(), false);
	Check("the interface is where the two differ", c.changed == 100u && c.common == 0u && c.previous == 0u && c.moving == 0u);
	std::fill(bare.begin(), bare.end(), uint16_t{ 0x3a00u });
	draw(50u, 100u);
	c = places->Compare(bare.data(), shown.data(), true);
	Check("half of it stayed", c.changed == 100u && c.common == 50u && c.previous == 100u);
	Check("the scene is another one everywhere else", c.moving == kPlaces - 150u);
	c = places->Compare(bare.data(), shown.data(), false);
	Check("after a gap nothing is known of the frame before", c.changed == 100u && c.common == 0u && c.previous == 0u && c.moving == 0u);
	c = places->Compare(bare.data(), bare.data(), true);
	Check("two that are the same", c.changed == 0u && c.common == 0u && c.previous == 100u && c.moving == 0u);
}
} // namespace

int main()
{
	Draws();
	Order();
	Believing();
	Reading();
	std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
	return failed ? 1 : 0;
}
