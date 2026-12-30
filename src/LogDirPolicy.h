#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
#include <ShlObj.h>
#endif

namespace log_dir
{
	enum class Choice : uint8_t
	{
		Primary = 0,
		Fallback = 1,
		Off = 2
	};

	inline constexpr size_t kMaxPathLen = 260u;

	inline Choice ChooseLogDir(bool primaryWritable, bool localAppDataOk) noexcept
	{
		if (primaryWritable)
			return Choice::Primary;
		if (localAppDataOk)
			return Choice::Fallback;
		return Choice::Off;
	}

	inline bool IsFallbackTriggerError(uint32_t win32Error) noexcept
	{
		// ERROR_PATH_NOT_FOUND (3), ERROR_ACCESS_DENIED (5), ERROR_WRITE_PROTECT (19)
		return win32Error == 3u || win32Error == 5u || win32Error == 19u;
	}

	inline std::wstring ApplyLongPathPrefix(std::wstring path)
	{
		if (path.size() >= kMaxPathLen && !path.starts_with(L"\\\\?\\"))
		{
			if (path.starts_with(L"\\\\"))
				return L"\\\\?\\UNC\\" + path.substr(2u);
			return L"\\\\?\\" + path;
		}
		return path;
	}

	inline std::wstring SanitizeExeStem(std::wstring_view raw)
	{
		std::wstring out;
		out.reserve(raw.size());
		for (const wchar_t ch : raw)
		{
			if (ch < 0x20 || ch == L'<' || ch == L'>' || ch == L':' || ch == L'"' ||
				ch == L'/' || ch == L'\\' || ch == L'|' || ch == L'?' || ch == L'*')
			{
				out.push_back(L'_');
			}
			else
			{
				out.push_back(ch);
			}
		}
		while (!out.empty() && (out.back() == L' ' || out.back() == L'.'))
			out.pop_back();
		if (out.empty())
			return L"unknown";
		return out;
	}

	inline std::string EscapeJsonString(std::string_view raw)
	{
		std::string out;
		out.reserve(raw.size() + 16u);
		for (const unsigned char ch : raw)
		{
			switch (ch)
			{
			case '\\': out += "\\\\"; break;
			case '"': out += "\\\""; break;
			case '\n': out += "\\n"; break;
			case '\r': out += "\\r"; break;
			case '\t': out += "\\t"; break;
			default:
				if (ch >= 0x20u)
					out.push_back(static_cast<char>(ch));
				break;
			}
		}
		return out;
	}

	inline std::string FormatLogDirJson(bool fallback, std::string_view pathUtf8)
	{
		std::string out;
		out.reserve(pathUtf8.size() + 48u);
		out += "{\"fallback\":";
		out += fallback ? "true" : "false";
		out += ",\"path\":\"";
		out += EscapeJsonString(pathUtf8);
		out += "\"}";
		return out;
	}

	// An empty log for this session. The one of the session before stays beside it as .previous.log: after a freeze a game is often started again
	// before anyone asks for the log. Not one of a start that never got to a game's frames, as a launcher's, over one that did: those are short
	// (after Valarck's v24, GPL-3.0)
	inline constexpr uintmax_t kLogWorthKeeping = 16u * 1024u;
	inline void StartLog(const std::filesystem::path& log)
	{
		std::error_code error;
		if (const auto size = std::filesystem::file_size(log, error); !error && size >= kLogWorthKeeping)
			std::filesystem::rename(log, std::filesystem::path(log).replace_extension(L".previous.log"), error); // over the one there. Fails: it's lost
		std::ofstream truncated(log, std::ios::trunc);
	}
} // namespace log_dir

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
namespace Log
{
	struct ResolvedLogDir
	{
		log_dir::Choice choice = log_dir::Choice::Off;
		std::filesystem::path dir;
		std::filesystem::path logPath;
		std::filesystem::path sessionPath;
	};

	namespace detail
	{
		inline bool ProbeFileWritable(const std::filesystem::path& path, DWORD& outError) noexcept
		{
			outError = 0u;
			HANDLE h = CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
				nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
			if (h != INVALID_HANDLE_VALUE)
			{
				CloseHandle(h);
				return true;
			}
			outError = GetLastError();
			return false;
		}

		inline std::wstring CurrentProcessExeStem() noexcept
		{
			try
			{
				std::wstring buf(MAX_PATH, L'\0');
				for (;;)
				{
					const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
					if (n == 0u)
						return L"unknown";
					if (n < buf.size())
					{
						buf.resize(n);
						return log_dir::SanitizeExeStem(std::filesystem::path(buf).stem().wstring());
					}
					if (buf.size() >= 32768u)
						return L"unknown";
					buf.resize(buf.size() * 2u);
				}
			}
			catch (...)
			{
				return L"unknown";
			}
		}
	} // namespace detail

	// Single log-directory resolver shared by Log.cpp and EarlyLoader.cpp.
	inline ResolvedLogDir ResolveLogDir(const std::filesystem::path& modulePath) noexcept
	{
		ResolvedLogDir res{};
		try
		{
			if (modulePath.empty())
				return res;

			const std::wstring stem = modulePath.stem().wstring();
			if (stem.empty())
				return res;

			const std::filesystem::path primaryDir = modulePath.parent_path();
			const std::wstring primaryLogW = log_dir::ApplyLongPathPrefix((primaryDir / (stem + L".log")).wstring());
			const std::wstring primarySessionW = log_dir::ApplyLongPathPrefix((primaryDir / (stem + L".session")).wstring());
			const std::filesystem::path primaryLogPath(primaryLogW);

			DWORD primaryErr = 0u;
			const bool primaryWritable = detail::ProbeFileWritable(primaryLogPath, primaryErr);

			bool localAppDataOk = false;
			std::filesystem::path fallbackDir;
			std::filesystem::path fallbackLogPath;
			std::filesystem::path fallbackSessionPath;

			if (!primaryWritable && log_dir::IsFallbackTriggerError(primaryErr))
			{
				PWSTR knownDir = nullptr;
				if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_CREATE, nullptr, &knownDir)) && knownDir)
				{
					const std::filesystem::path base(knownDir);
					CoTaskMemFree(knownDir);
					knownDir = nullptr;

					const std::wstring exeStem = detail::CurrentProcessExeStem();
					const std::wstring dirW = log_dir::ApplyLongPathPrefix((base / L"dlssg-to-xefg" / exeStem).wstring());
					const int mkRes = SHCreateDirectoryExW(nullptr, dirW.c_str(), nullptr);
					if (mkRes == ERROR_SUCCESS || mkRes == ERROR_ALREADY_EXISTS)
					{
						fallbackDir = std::filesystem::path(dirW);
						fallbackLogPath = std::filesystem::path(
							log_dir::ApplyLongPathPrefix((fallbackDir / (stem + L".log")).wstring()));
						fallbackSessionPath = std::filesystem::path(
							log_dir::ApplyLongPathPrefix((fallbackDir / (stem + L".session")).wstring()));
						DWORD fbErr = 0u;
						localAppDataOk = detail::ProbeFileWritable(fallbackLogPath, fbErr);
					}
				}
				else if (knownDir)
				{
					CoTaskMemFree(knownDir);
				}
			}

			res.choice = log_dir::ChooseLogDir(primaryWritable, localAppDataOk);
			if (res.choice == log_dir::Choice::Primary)
			{
				res.dir = primaryDir;
				res.logPath = primaryLogPath;
				res.sessionPath = std::filesystem::path(primarySessionW);
			}
			else if (res.choice == log_dir::Choice::Fallback)
			{
				res.dir = fallbackDir;
				res.logPath = fallbackLogPath;
				res.sessionPath = fallbackSessionPath;
			}
		}
		catch (...)
		{
			res = ResolvedLogDir{};
		}
		return res;
	}
} // namespace Log
#endif
