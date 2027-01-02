// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

// What goes for the game's picture without its interface where the game gives none (FindHudless.h). Nothing in here knows a graphics API.
//
// Which draws are interface, what becomes of a picture that is drawn over, copied and finished in the order of the GPU, and that the picture from before
// the back buffer's last scene is looked at: after the capture of DLSSNR-AMD 0.1.2 (nr_hud_capture.hpp, MIT, Copyright (c) 2026 mochizuki0323). When a
// picture is believed: after scene_feed::layers::Proof of the standalone edition (third_party/scene_feed/scene_feed/layer_policy.h), see NOTICE.md
namespace find_hudless
{

// ---- What a draw is -------------------------------------------------------------------------------------------------------------------------

enum class Draw : uint8_t
{
	Nothing,
	Scene,
	Wash,      // over the whole picture and blended with it: a glow or a tint, or the interface from a texture of its own
	Interface,
};

// Of a pipeline. Not known: it was made before the hooks were there, or comes out of a library
struct Pipeline
{
	bool known = false, depth = false, blends = false; // depth: it is drawn by how deep it is
};

struct Call
{
	uint32_t vertices = 0u, instances = 0u;
	bool indirect = false;  // only the GPU knows how many
	bool hasDepth = false;  // a depth buffer is bound
	bool whole = false;     // nothing cuts it off before the picture's edges
};

constexpr Draw KindOf(const Pipeline& p, const Call& c) noexcept
{
	if (!c.indirect && (c.vertices == 0u || c.instances == 0u))
		return Draw::Nothing;
	if (c.hasDepth && (p.depth || !p.known))
		return Draw::Scene;
	if (!c.indirect && c.whole && c.vertices <= 6u && c.instances == 1u)
		return p.known && p.blends ? Draw::Wash : Draw::Scene;
	return Draw::Interface;
}

// ---- The order of the GPU -------------------------------------------------------------------------------------------------------------------

using Id = uintptr_t; // of a picture: its address, or its number

enum class What : uint8_t
{
	Scene,     // drawn, cleared or written by a shader
	Wash,
	Interface,
	Kept,      // copied to one of the mod's
	Finished,  // it's read from now on, or a shader writes the next thing into it. copy: what it was then, if that was copied
	Copied,    // the whole of from was copied into it
};

struct Note
{
	What what = What::Scene;
	uint32_t copy = 0u;     // the number of one of the mod's copies
	Id picture = 0u, from = 0u;
};

// Where the picture is looked for, one after the other
inline constexpr uint32_t kOver = 0u;      // what was in the shown one, or the one it was copied from, before the first thing was drawn over it
inline constexpr uint32_t kOverWash = 1u;  // the same, with what goes over the whole picture counted as the scene's
inline constexpr uint32_t kSide = 2u;      // and from here on the pictures of the same size that were finished before the shown one got its scene, the last first
inline constexpr uint32_t kSides = 5u, kSources = kSide + kSides;

constexpr bool OverOnly(uint32_t source) noexcept { return source < kSide; }

// The pictures in the order in which the GPU gets to what is done to them
class Pictures
{
public:
	void Clear() noexcept { *this = {}; }

	void Put(const Note& n) noexcept
	{
		if (!n.picture)
			return;
		++now_;
		Picture& p = Of(n.picture);
		switch (n.what)
		{
		case What::Scene:
			p.bare[0] = p.bare[1] = 0u;
			p.over[0] = p.over[1] = false;
			p.scene = now_;
			break;
		case What::Wash:
			p.over[0] = true;
			p.bare[1] = 0u;
			p.over[1] = false;
			break;
		case What::Interface:
			p.over[0] = p.over[1] = true;
			break;
		case What::Kept:
			for (uint32_t i = 0u; i < 2u; ++i)
				if (!p.over[i])
					p.bare[i] = n.copy;
			break;
		case What::Finished:
			// A copy from the end is of no use where something was drawn over it before, maybe by another list
			done_[doneCount_++ % kDone] = { n.picture, p.over[0] || !n.copy ? p.bare[0] : n.copy, now_ };
			break;
		case What::Copied:
		{
			if (n.from == n.picture)
				break;
			const Picture from = n.from ? Of(n.from) : Picture{};
			Picture& to = Of(n.picture); // Of() can have moved it
			std::copy_n(from.bare, 2, to.bare);
			std::copy_n(from.over, 2, to.over);
			to.scene = from.scene ? from.scene : now_;
			to.from = n.from;
			break;
		}
		}
	}

	// The copy that a source has for the picture that is shown now, 0: none
	uint32_t Copy(Id shown, uint32_t source) const noexcept
	{
		const Picture* const p = Find(shown);
		if (OverOnly(source))
			return p ? p->bare[source] : 0u;
		uint32_t copy = 0u;
		EachSide(shown, [&](uint32_t nth, const Done& d) {
			if (nth != source - kSide)
				return true;
			copy = d.copy;
			return false;
		});
		return copy;
	}

	// Something is drawn over its scene already. washed: what goes over the whole picture is the scene's
	bool Over(Id picture, bool washed) const noexcept
	{
		const Picture* const p = Find(picture);
		return p && p->over[washed ? 1 : 0];
	}

	// That picture was shown, so the frame is over
	void Shown(Id shown) noexcept
	{
		++frame_;
		EachSide(shown, [&](uint32_t nth, const Done& d) {
			Recent& r = recent_[nth];
			if (std::find_if(r.ids.begin(), r.ids.end(), [&](const auto& i) { return i.picture == d.picture; }) == r.ids.end())
				r.ids[r.next++ % r.ids.size()].picture = d.picture;
			for (auto& i : r.ids)
				if (i.picture == d.picture)
					i.frame = frame_;
			return true;
		});
		const Picture* p = Find(shown);
		cut_ = p && p->scene ? p->scene : now_;
		// Where it comes from counts as it does, as far back as pictures are copied
		Id at = shown;
		for (uint32_t i = 0u; i < 4u && at; ++i)
		{
			Picture& q = Of(at);
			q.chained = frame_;
			at = q.from;
		}
	}

	// What is drawn over this one counts: it was shown, or copied into one that was, not long ago
	bool Chained(Id picture) const noexcept
	{
		const Picture* const p = Find(picture);
		return p && p->chained && frame_ - p->chained <= kLong;
	}
	// This one was among the last of the frame's pictures, the nth before the shown one
	bool Side(Id picture, uint32_t nth) const noexcept
	{
		if (nth >= kSides || !picture)
			return false;
		const auto& ids = recent_[nth].ids;
		return std::any_of(ids.begin(), ids.end(), [&](const auto& i) { return i.picture == picture && frame_ - i.frame <= kLong; });
	}

private:
	static constexpr uint32_t kMost = 32u, kDone = 64u, kLong = 30u;

	struct Picture
	{
		Id id = 0u, from = 0u;   // the one that it was copied from last
		uint32_t bare[2]{};      // the copies without what is drawn over it: the first without what goes over the whole picture either
		bool over[2]{};
		uint64_t scene = 0u, used = 0u;
		uint32_t chained = 0u;
	};
	struct Done
	{
		Id picture = 0u;
		uint32_t copy = 0u;
		uint64_t at = 0u;
	};
	struct Recent
	{
		struct Seen { Id picture = 0u; uint32_t frame = 0u; };
		std::array<Seen, 8> ids{};
		uint32_t next = 0u;
	};

	const Picture* Find(Id id) const noexcept
	{
		const auto at = std::find_if(pictures_.begin(), pictures_.end(), [&](const Picture& p) { return p.id == id; });
		return id && at != pictures_.end() ? &*at : nullptr;
	}
	// The one that nothing was done to for the longest makes room
	Picture& Of(Id id) noexcept
	{
		Picture* oldest = &pictures_[0];
		for (Picture& p : pictures_)
		{
			if (p.id == id)
			{
				p.used = now_;
				return p;
			}
			if (p.used < oldest->used)
				oldest = &p;
		}
		*oldest = {};
		oldest->id = id;
		oldest->used = now_;
		return *oldest;
	}
	// What was finished between the frame before's last scene and this one's, the last first
	template <class F> void EachSide(Id shown, F&& f) const
	{
		const Picture* const p = Find(shown);
		const uint64_t until = p && p->scene ? p->scene : (std::numeric_limits<uint64_t>::max)();
		uint32_t nth = 0u;
		for (uint32_t i = 0u; i < (std::min)(doneCount_, kDone) && nth < kSides; ++i)
		{
			const Done& d = done_[(doneCount_ - 1u - i) % kDone];
			if (d.at <= cut_)
				break;
			if (d.at >= until || d.picture == shown)
				continue;
			if (!f(nth++, d))
				break;
		}
	}

	std::array<Picture, kMost> pictures_{};
	std::array<Done, kDone> done_{};
	std::array<Recent, kSides> recent_{};
	uint64_t now_ = 1u, cut_ = 1u;
	uint32_t doneCount_ = 0u, frame_ = 0u;
};

// ---- Whether a picture is believed ---------------------------------------------------------------------------------------------------------

// Of two pictures, looked at in so many places
inline constexpr uint32_t kColumns = 128u, kRows = 72u, kPlaces = kColumns * kRows;

struct Counts
{
	uint32_t changed = 0u;  // the shown one has something else there
	uint32_t common = 0u;   // and had in the frame before
	uint32_t previous = 0u; // it had in the frame before
	uint32_t moving = 0u;   // in neither of the two, and the scene is another one now
};

// As CompareCS (FindHudless.cpp) counts, for an API where the places themselves are read back. Four half floats for each
class Places
{
public:
	// goesOn: the last call was for the frame before, with a picture from the same source
	Counts Compare(const uint16_t* bare, const uint16_t* shown, bool goesOn) noexcept
	{
		Counts c;
		for (uint32_t i = 0u; i < kPlaces; ++i, bare += 4, shown += 4)
		{
			bool differs = false;
			float a[3]{};
			for (uint32_t k = 0u; k < 3u; ++k)
			{
				a[k] = Half(bare[k]);
				const float b = Half(shown[k]);
				differs = differs || std::fabs(a[k] - b) > 0.00024f * (std::max)(1.0f, (std::max)(std::fabs(a[k]), std::fabs(b)));
			}
			const float luma = (std::max)(0.0f, a[0] * 0.2126f + a[1] * 0.7152f + a[2] * 0.0722f);
			const auto level = static_cast<uint8_t>(std::lround(255.0f * luma / (0.7f + luma)));
			const Place old = goesOn ? was_[i] : Place{};
			c.changed += differs ? 1u : 0u;
			c.common += differs && old.differed ? 1u : 0u;
			c.previous += old.differed ? 1u : 0u;
			c.moving += goesOn && !differs && !old.differed && std::abs(int{ level } - int{ old.level }) >= 8 ? 1u : 0u;
			was_[i] = { level, differs };
		}
		return c;
	}

	// What isn't a number counts as nothing
	static float Half(uint16_t h) noexcept
	{
		const uint32_t exponent = h >> 10u & 31u, mantissa = h & 1023u;
		const float size = exponent == 31u ? 0.0f : exponent ? std::ldexp(static_cast<float>(1024u + mantissa), static_cast<int>(exponent) - 25) :
			std::ldexp(static_cast<float>(mantissa), -24);
		return h & 0x8000u ? -size : size;
	}

private:
	struct Place { uint8_t level = 0u; bool differed = false; };
	std::array<Place, kPlaces> was_{};
};

// An interface covers a part of the scene, and stays there while the scene moves. Until a picture has shown that in so many frames it isn't used
class Trial
{
public:
	static constexpr uint32_t kSure = 15u;
	static constexpr uint32_t kMissing = 12u, kWrong = 30u, kSame = 120u; // frames in a row, and then the next source has its turn
	static constexpr uint32_t kLost = 60u, kCovered = 600u;               // the same for one that was believed
	static constexpr uint32_t kRest = 300u;                               // none of them: after so many frames all over again
	static constexpr uint32_t kDoubts = 4u;                               // wrong frames in a row after which a believed one isn't used, and good ones to be used again

	void Clear() noexcept { *this = {}; }

	uint32_t Source() const noexcept { return source_; }
	bool Rests() const noexcept { return rest_ != 0u; } // nothing is to be copied
	bool Sure() const noexcept { return sure_; }
	// It was believed, and is another picture altogether now: a menu over all of the scene, or the game does things in another order
	bool Doubts() const noexcept { return doubts_; }
	uint32_t Good() const noexcept { return good_; }
	uint32_t Rounds() const noexcept { return rounds_; } // through all of them

	// A frame was shown. had: the source had a copy for it
	void Shown(bool had) noexcept
	{
		if (rest_)
		{
			--rest_;
			return;
		}
		missing_ = had ? 0u : missing_ + 1u;
		if (sure_ && missing_ >= kLost)
			Start(source_); // it's looked for from here on
		else if (!sure_ && missing_ >= kMissing)
			Next();
	}

	// What the GPU counted for a copy of source, frames later
	void Compared(const Counts& c, uint64_t frame, uint32_t source) noexcept
	{
		if (rest_ || source != source_ || !frame || frame <= last_)
			return;
		const bool goesOn = last_ && frame - last_ <= 12u;
		last_ = frame;
		const bool possible = c.changed <= kPlaces && c.previous <= kPlaces && c.common <= c.changed && c.common <= c.previous && c.moving <= kPlaces;
		const bool some = possible && c.changed >= 3u && c.changed * 4u < kPlaces;
		if (sure_)
		{
			// A menu over the whole picture says nothing about what is behind it. For as long as this it's asked again
			const bool right = some || (possible && c.changed < 3u);
			wrong_ = right ? 0u : wrong_ + 1u;
			good_ = right ? good_ + 1u : 0u;
			if (doubts_ ? good_ >= kDoubts : wrong_ >= kDoubts)
				doubts_ = !doubts_;
			if (wrong_ >= kCovered)
				Start(source_);
			return;
		}
		const bool stays = some && goesOn && c.common * 3u >= c.previous + c.changed;
		if (stays)
		{
			wrong_ = same_ = 0u;
			if (c.moving >= kPlaces / 40u && ++good_ >= kSure)
				sure_ = true;
			return;
		}
		good_ = 0u;
		if (possible && c.changed < 3u)
		{
			if (++same_ >= kSame)
				Next();
		}
		else if (++wrong_ >= kWrong)
			Next();
	}

private:
	void Start(uint32_t source) noexcept
	{
		source_ = source;
		sure_ = doubts_ = false;
		good_ = missing_ = wrong_ = same_ = 0u;
		last_ = 0u;
	}
	void Next() noexcept
	{
		const bool all = source_ + 1u >= kSources;
		Start(all ? 0u : source_ + 1u);
		if (all)
		{
			rest_ = kRest;
			++rounds_;
		}
	}

	uint32_t source_ = 0u, good_ = 0u, missing_ = 0u, wrong_ = 0u, same_ = 0u, rest_ = 0u, rounds_ = 0u;
	uint64_t last_ = 0u;
	bool sure_ = false, doubts_ = false;
};

} // namespace find_hudless
