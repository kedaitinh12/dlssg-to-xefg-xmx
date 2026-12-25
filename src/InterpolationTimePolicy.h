#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace xefg_time
{
	// Only for the offline query. Never cache the live module's answer here.
	class OfflineProbe
	{
		enum class State { Empty, Scanning, Unsupported, Supported };
		State state = State::Empty;
		std::thread::id owner;
		std::mutex mutex;
		std::condition_variable ready;

	public:
		template<class Scan>
		bool Query(Scan scan, std::chrono::milliseconds budget = std::chrono::milliseconds{250})
		{
			std::unique_lock lock(mutex);
			if (state == State::Scanning)
			{
				// Same-thread loader callbacks must not wait on themselves. Bound
				// other waits too: the caller may hold a lock needed by the scan.
				if (owner == std::this_thread::get_id() ||
					!ready.wait_for(lock, budget, [this] { return state != State::Scanning; }))
					return false;
			}
			if (state != State::Empty)
				return state == State::Supported;

			state = State::Scanning;
			owner = std::this_thread::get_id();
			lock.unlock();
			bool supported = false;
			try { supported = scan(); }
			catch (...) { supported = false; }
			lock.lock();
			owner = {};
			state = supported ? State::Supported : State::Unsupported;
			lock.unlock();
			ready.notify_all();
			return supported;
		}
	};

	constexpr bool FitsImage(unsigned offset, unsigned size, unsigned limit) noexcept
	{
		return size != 0 && offset < limit && size <= limit - offset;
	}

	template<class Params>
	void Publish(Params& params, bool supported)
	{
		params.Set("FrameInterpolation.SupportsInterpolationTime", supported ? 1 : 0);
		params.Set("DLSSG.SupportsInterpolationTime", supported ? 1 : 0);
	}

	enum class Source : unsigned char
	{
		None = 0,
		Current = 1,
		Legacy = 2,
	};

	struct Lookup
	{
		Source source = Source::None;
		float value = 0.0f;
		bool explicitZero = false;
	};

	// Read returns true for a successful NGX lookup, including an explicit zero.
	template<class Read>
	Lookup ResolveDetailed(Read read)
	{
		Lookup out{};
		float t = 0.0f;
		if (read("FrameInterpolation.InterpolationTime", t))
			out.source = Source::Current;
		else if (read("DLSSG.InterpolationTime", t))
			out.source = Source::Legacy;
		else
			return out;
		out.explicitZero = (t == 0.0f);
		out.value = (t > 0.0f && t < 1.0f) ? t : 0.0f;
		return out;
	}

	// Read returns true for a successful NGX lookup, including an explicit zero.
	template<class Read>
	float Resolve(Read read)
	{
		return ResolveDetailed(read).value;
	}
}
