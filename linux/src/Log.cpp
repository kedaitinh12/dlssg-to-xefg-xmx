#include "Log.h"
#include "Build.h"
#include "Util.h"

#include <cstdint>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>

void Log::Write(std::string_view level, std::string_view message)
{
	static std::mutex mutex;
	static std::ofstream file = []
		{
			std::ofstream log(WritablePath(".log"), std::ios::trunc);
			log << "XeMFG for Linux, " << Build::Name() << "\n";
			return log;
		}();

	timespec clock{};
	clock_gettime(CLOCK_REALTIME, &clock);
	tm now{};
	localtime_r(&clock.tv_sec, &now);
	const auto line = std::format("[{:02}:{:02}:{:02}.{:03}] [{}] {}\n", now.tm_hour, now.tm_min, now.tm_sec, clock.tv_nsec / 1000000, level,
		message);

	std::scoped_lock lock(mutex);
	file << line << std::flush;
}

void Log::Counted(std::string_view level, const std::string& message)
{
	// Messages with something in them that is new every time would only fill it
	constexpr size_t MaxMessages = 200;
	static std::mutex mutex;
	static std::map<std::string, uint64_t> counts;
	uint64_t count = 0, next = 1;
	{
		std::scoped_lock lock(mutex);
		if (counts.size() == MaxMessages && !counts.contains(message))
			return;
		count = ++counts[message];
		if (counts.size() == MaxMessages && count == 1)
			Write("warn", "The next message is the last new one of those that can come with every frame");
	}

	while (next < count)
		next *= 10;
	if (next == count)
		Write(level, count == 1 ? message : std::format("{} ({} times so far)", message, count));
}
