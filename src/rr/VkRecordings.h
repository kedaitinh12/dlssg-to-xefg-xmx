// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

// What has to be known of a Vulkan game for ray reconstruction to be recorded into its command buffers (OpenRrVk.cpp). Without Windows and without a
// driver, for the tests.
namespace rr
{

// When what was recorded into the game's command buffers is over. Nothing tells of it: how a game resets its command buffers would have to be followed
// through six functions. So each recording ends with an event that the graphics card sets, and that is looked at with the next pictures
template <class Event> class Recordings
{
public:
	static constexpr uint64_t kSince = 3u;   // pictures, until the rest of the command buffer is over as well
	static constexpr uint64_t kNever = 120u; // it was never handed in
	static constexpr uint64_t kAgain = 8u;   // the same one is recorded into once more, and that can't be for the same picture

	// Before a picture is recorded into command. isSet(event): the graphics card has been there. over(a command buffer): nothing of what was recorded into it
	// until now is in use any more
	template <class IsSet, class Over> void Next(const void* command, IsSet&& isSet, Over&& over)
	{
		++picture_;
		// One that can be recorded into again isn't on the graphics card: if any of it ever was there, all of it has been
		End(isSet, over, [command](const void* of, bool every, bool any, uint64_t age) {
			return (every && age >= kSince) || age >= kNever || (of == command && (any || age >= kAgain));
		});
	}
	// Some seconds after the last picture: all that was ever handed in is over
	template <class IsSet, class Over> void Rest(IsSet&& isSet, Over&& over)
	{
		End(isSet, over, [](const void*, bool, bool any, uint64_t) { return any; });
	}
	// What was recorded ends with this event. Null: there is none, and it goes by its age alone
	void Add(const void* command, Event event) { all_.push_back({ command, event, picture_ }); }
	// One to be used again, once it has been reset. Null: a new one is needed
	Event Take() noexcept
	{
		if (free_.empty())
			return Event{};
		const Event e = free_.back();
		free_.pop_back();
		return e;
	}
	size_t Count() const noexcept { return all_.size(); }
	// All events that there are, before the device goes
	std::vector<Event> Clear()
	{
		std::vector<Event> events = std::exchange(free_, {});
		for (const One& o : all_)
			if (o.event)
				events.push_back(o.event);
		all_.clear();
		return events;
	}

private:
	// if_(a command buffer, whether all of its events are set, whether any is, the pictures since it was recorded into last)
	template <class IsSet, class Over, class If> void End(IsSet&& isSet, Over&& over, If&& if_)
	{
		for (size_t i = 0u; i < all_.size();)
		{
			const void* const of = all_[i].command;
			bool every = true, any = false;
			uint64_t newest = 0u;
			for (const One& o : all_)
				if (o.command == of)
				{
					const bool set = !o.event || isSet(o.event);
					any = any || (set && o.event);
					every = every && set;
					newest = (std::max)(newest, o.picture);
				}
			if (!if_(of, every, any, picture_ - newest))
			{
				++i;
				continue;
			}
			for (const One& o : all_)
				if (o.command == of && o.event)
					free_.push_back(o.event);
			std::erase_if(all_, [of](const One& o) { return o.command == of; });
			over(of);
			i = 0u;
		}
	}

	struct One
	{
		const void* command;
		Event event;
		uint64_t picture;
	};
	std::vector<One> all_;
	std::vector<Event> free_;
	uint64_t picture_ = 0u;
};

// A queue family of the graphics card, and how many of its queues the game takes
struct QueueFamily
{
	bool computes = false;
	uint32_t has = 0u, taken = 0u;
};
// OpenRR needs a queue that computes for itself, to make its network ready beside the game. Vulkan only has as many as the driver says
inline bool HasQueueLeft(std::span<const QueueFamily> families) noexcept
{
	return std::any_of(families.begin(), families.end(), [](const QueueFamily& f) { return f.computes && f.taken < f.has; });
}

} // namespace rr
