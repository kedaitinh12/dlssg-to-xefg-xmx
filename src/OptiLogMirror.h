#pragma once

#include "optiscaler_plugin.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>

// Mirrors warnings, errors, and whitelisted status lines to OptiScaler.log via OptiPluginApi::Log.
// Pure C++ (no Windows headers) so unit tests run natively on Linux and Windows.
namespace OptiLogMirror
{
	inline constexpr uint32_t kDefaultMaxLinesPerSecond = 20u;
	inline constexpr uint64_t kRateWindowMs = 1000u;
	// Per session: a warning that fires every frame would otherwise add 20 lines/s to OptiScaler.log for hours
	inline constexpr uint32_t kDefaultSessionCap = 2000u;
	inline constexpr const char* kCapNotice =
		"log mirror cap reached, further lines only in dlssg_to_xefg_intel_is_better.log";

	namespace detail
	{
		inline bool IsAsciiSpace(char c) noexcept
		{
			return c == ' ' || c == '\t' || c == '\r' || c == '\n';
		}

		inline char ToLowerAscii(char c) noexcept
		{
			return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
		}

		inline std::string_view TrimAscii(std::string_view s) noexcept
		{
			while (!s.empty() && IsAsciiSpace(s.front()))
				s.remove_prefix(1);
			while (!s.empty() && IsAsciiSpace(s.back()))
				s.remove_suffix(1);
			return s;
		}

		inline bool EqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept
		{
			if (a.size() != b.size())
				return false;
			for (size_t i = 0; i < a.size(); ++i)
			{
				if (ToLowerAscii(a[i]) != ToLowerAscii(b[i]))
					return false;
			}
			return true;
		}

		inline bool StartsWithToken(std::string_view msg, std::string_view prefix) noexcept
		{
			if (!msg.starts_with(prefix))
				return false;
			if (msg.size() == prefix.size())
				return true;
			const char next = msg[prefix.size()];
			return next == ' ' || next == '\t' || next == '_' || next == ':' || next == '=';
		}
	} // namespace detail

	// Parses XEFG_OPTI_LOG_MIRROR: enabled by default; disabled on "0", "false", "off", "no".
	inline bool ParseEnvEnabled(std::string_view rawValue) noexcept
	{
		const std::string_view v = detail::TrimAscii(rawValue);
		if (v.empty())
			return true;
		if (v == "0" ||
			detail::EqualsIgnoreCaseAscii(v, "false") ||
			detail::EqualsIgnoreCaseAscii(v, "off") ||
			detail::EqualsIgnoreCaseAscii(v, "no"))
		{
			return false;
		}
		return true;
	}

	inline OptiLogLevel MapLevel(std::string_view level) noexcept
	{
		if (level == "error")
			return OptiLog_Error;
		if (level == "warn")
			return OptiLog_Warn;
		if (level == "info")
			return OptiLog_Info;
		return OptiLog_Debug;
	}

	inline bool ShouldMirror(std::string_view level, std::string_view message) noexcept
	{
		if (message.empty())
			return false;

		if (level == "warn" || level == "error")
			return true;

		if (level != "info")
			return false;

		if (message.starts_with("xefg_host \"state\"") ||
			detail::StartsWithToken(message, "xefg_host_init") ||
			detail::StartsWithToken(message, "log_dir") ||
			detail::StartsWithToken(message, "plugin_api") ||
			detail::StartsWithToken(message, "plugin_settings") ||
			detail::StartsWithToken(message, "cuda_route") ||
			detail::StartsWithToken(message, "wmma_route"))
		{
			return true;
		}

		// MfgPort events are formatted by mfg_port::Event as "MfgPort <stage> <fields>".
		constexpr std::string_view kMfgPortPrefix = "MfgPort ";
		if (message.starts_with(kMfgPortPrefix))
		{
			const std::string_view rest = message.substr(kMfgPortPrefix.size());
			if (detail::StartsWithToken(rest, "cuda_route") ||
				detail::StartsWithToken(rest, "wmma_route"))
			{
				return true;
			}
		}

		return false;
	}

	class RateLimiter
	{
	public:
		explicit RateLimiter(uint32_t maxPerSecond = kDefaultMaxLinesPerSecond,
			uint64_t windowMs = kRateWindowMs) noexcept
			: maxPerSecond_(maxPerSecond)
			, windowMs_(windowMs > 0 ? windowMs : kRateWindowMs)
		{
		}

		bool TryAcquire(uint64_t nowMs) noexcept
		{
			if (maxPerSecond_ == 0u)
				return false;
			if (!hasWindow_ || nowMs < windowStartMs_ || (nowMs - windowStartMs_) >= windowMs_)
			{
				hasWindow_ = true;
				windowStartMs_ = nowMs;
				countInWindow_ = 1u;
				return true;
			}
			if (countInWindow_ >= maxPerSecond_)
				return false;
			++countInWindow_;
			return true;
		}

		void Reset() noexcept
		{
			hasWindow_ = false;
			windowStartMs_ = 0u;
			countInWindow_ = 0u;
		}

		uint32_t MaxPerSecond() const noexcept { return maxPerSecond_; }

	private:
		uint32_t maxPerSecond_ = kDefaultMaxLinesPerSecond;
		uint64_t windowMs_ = kRateWindowMs;
		bool hasWindow_ = false;
		uint64_t windowStartMs_ = 0u;
		uint32_t countInWindow_ = 0u;
	};

	class Dispatcher
	{
	public:
		explicit Dispatcher(uint32_t maxPerSecond = kDefaultMaxLinesPerSecond,
			uint32_t sessionCap = kDefaultSessionCap) noexcept
			: limiter_(maxPerSecond)
			, sessionCap_(sessionCap)
		{
		}

		uint32_t MirroredCount() const noexcept
		{
			std::scoped_lock lock(mutex_);
			return mirrored_;
		}

		void SetEnabled(bool enabled) noexcept
		{
			enabled_.store(enabled, std::memory_order_release);
		}

		bool IsEnabled() const noexcept
		{
			return enabled_.load(std::memory_order_acquire);
		}

		void SetSink(const OptiPluginApi* optiApi, OptiPlugin* plugin) noexcept
		{
			std::scoped_lock lock(mutex_);
			if (OPTI_API_HAS(optiApi, Log) && plugin != nullptr)
			{
				api_ = optiApi;
				plugin_ = plugin;
				active_.store(true, std::memory_order_release);
			}
			else
			{
				api_ = nullptr;
				plugin_ = nullptr;
				active_.store(false, std::memory_order_release);
			}
		}

		bool HasSink() const noexcept
		{
			return active_.load(std::memory_order_acquire);
		}

		void ResetRateLimit() noexcept
		{
			std::scoped_lock lock(mutex_);
			limiter_.Reset();
		}

		bool TryMirror(std::string_view level, std::string_view message, uint64_t nowMs) noexcept
		{
			if (!active_.load(std::memory_order_acquire) || !enabled_.load(std::memory_order_relaxed))
				return false;
			if (!ShouldMirror(level, message))
				return false;

			thread_local bool sInMirror = false;
			if (sInMirror)
				return false;

			using LogFn = void (*)(OptiPlugin*, OptiLogLevel, const char*);
			LogFn logFn = nullptr;
			OptiPlugin* plugin = nullptr;
			bool capNotice = false;
			{
				std::scoped_lock lock(mutex_);
				if (!OPTI_API_HAS(api_, Log) || plugin_ == nullptr)
					return false;
				if (mirrored_ >= sessionCap_)
					return false;
				if (!limiter_.TryAcquire(nowMs))
					return false;
				++mirrored_;
				capNotice = mirrored_ == sessionCap_;
				logFn = api_->Log;
				plugin = plugin_;
			}

			struct ReentrancyGuard
			{
				bool& flag;
				explicit ReentrancyGuard(bool& f) noexcept : flag(f) { flag = true; }
				~ReentrancyGuard() noexcept { flag = false; }
			} guard(sInMirror);

			try
			{
				if (capNotice)
				{
					// The cap's last slot carries the notice instead of the line
					logFn(plugin, OptiLog_Warn, kCapNotice);
					return false;
				}
				const std::string nullTerminated(message);
				logFn(plugin, MapLevel(level), nullTerminated.c_str());
				return true;
			}
			catch (...)
			{
				return false;
			}
		}

	private:
		mutable std::mutex mutex_;
		std::atomic_bool active_{ false };
		std::atomic_bool enabled_{ true };
		const OptiPluginApi* api_ = nullptr;
		OptiPlugin* plugin_ = nullptr;
		RateLimiter limiter_;
		uint32_t sessionCap_ = kDefaultSessionCap;
		uint32_t mirrored_ = 0u;
	};
} // namespace OptiLogMirror
