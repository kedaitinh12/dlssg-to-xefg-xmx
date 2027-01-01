#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// An upscaler or a denoiser that somebody else made can end the game: when it's made, or in its first pictures. The choice is in the settings by
// then, so the game would end there at every start, and often long after the menu could still be reached, as an upscaler is only made when a level
// begins. So a file beside those dlls says which choice is being tried, from before it is made until it has done 30 pictures. Still there at
// the next start: that choice is left out, and the one that worked last is taken, until the player picks the other one anew or its files change.
//
// A choice that has worked is never marked again, so this costs a start nothing. Where the file can't be written the game goes on without

#include <Windows.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

namespace choice_trial
{

// What the file has. A choice is a number that isn't 0
struct Record
{
	uint64_t files = 0u;              // the dlls that it is about
	std::vector<uint64_t> worked;     // the last one is the one that worked last
	std::vector<uint64_t> failed;
	uint64_t trying = 0u;
	uint32_t process = 0u;            // that tries it

	static constexpr size_t kMost = 16u;

	static bool Has(const std::vector<uint64_t>& in, uint64_t choice) noexcept { return std::find(in.begin(), in.end(), choice) != in.end(); }
	static void Put(std::vector<uint64_t>& in, uint64_t choice)
	{
		std::erase(in, choice);
		if (in.size() >= kMost)
			in.erase(in.begin());
		in.push_back(choice);
	}

	std::string Text() const
	{
		char line[96];
		std::string text;
		const auto say = [&](const char* what, uint64_t a, uint64_t b = 0u) {
			std::snprintf(line, sizeof(line), "%s %llx %llx\n", what, static_cast<unsigned long long>(a), static_cast<unsigned long long>(b));
			text += line;
		};
		say("files", files);
		for (const uint64_t c : worked)
			say("worked", c);
		for (const uint64_t c : failed)
			say("failed", c);
		if (trying != 0u)
			say("trying", trying, process);
		return text;
	}
	static Record From(const std::string& text)
	{
		Record r;
		for (size_t at = 0u; at < text.size();)
		{
			const size_t end = (std::min)(text.find('\n', at), text.size());
			char what[8]{};
			unsigned long long a = 0u, b = 0u;
#ifdef _MSC_VER
			const int read = sscanf_s(text.substr(at, end - at).c_str(), "%7s %llx %llx", what, static_cast<unsigned>(sizeof(what)), &a, &b);
#else
			const int read = std::sscanf(text.substr(at, end - at).c_str(), "%7s %llx %llx", what, &a, &b);
#endif
			const std::string is = what;
			if (read >= 2 && is == "files")
				r.files = a;
			else if (read >= 2 && a != 0u && is == "worked")
				Put(r.worked, a);
			else if (read >= 2 && a != 0u && is == "failed")
				Put(r.failed, a);
			else if (read == 3 && a != 0u && is == "trying")
				r.trying = a, r.process = static_cast<uint32_t>(b);
			at = end + 1u;
		}
		return r;
	}
};

class Trial
{
public:
	static constexpr uint32_t kPictures = 30u;

	// folder: with the dlls. Only the first call counts. ended: the choice that an earlier game ended with, for the log
	void Open(const std::filesystem::path& folder, uint64_t& ended) noexcept
	{
		ended = 0u;
		std::scoped_lock lock(mutex_);
		if (opened_)
			return;
		opened_ = true;
		try
		{
			std::error_code error;
			if (folder.empty() || !std::filesystem::is_directory(folder, error))
				return;
			file_ = folder / L"XeMFG-tried.txt";
			record_ = Record::From(Read());
			if (const uint64_t files = Files(folder); files != record_.files)
			{
				record_ = {}; // another version may do what this one couldn't, and the other way round
				record_.files = files;
				return;
			}
			if (record_.trying == 0u || Alive(record_.process))
				return;
			ended = record_.trying;
			std::erase(record_.worked, ended);
			Record::Put(record_.failed, ended);
			record_.trying = 0u;
			Write();
		}
		catch (...)
		{
			file_.clear();
		}
	}

	// What the settings have, as often as they are looked at. Another one than before is the player's, who may try one again that ended a game
	void Wanted(uint64_t choice) noexcept
	{
		std::scoped_lock lock(mutex_);
		if (seen_ && choice != wanted_)
			AgainLocked(choice);
		seen_ = true;
		wanted_ = choice;
	}
	void Again(uint64_t choice) noexcept
	{
		std::scoped_lock lock(mutex_);
		AgainLocked(choice);
	}
	// What to take for it: itself, the one that worked last, or 0 where none has
	uint64_t Instead(uint64_t choice) noexcept
	{
		std::scoped_lock lock(mutex_);
		if (!Record::Has(record_.failed, choice))
			return choice;
		return record_.worked.empty() ? 0u : record_.worked.back();
	}

	// Before its dll is loaded
	void Begin(uint64_t choice) noexcept
	{
		std::scoped_lock lock(mutex_);
		if (choice == 0u || file_.empty() || Record::Has(record_.worked, choice) || (record_.trying != 0u && record_.process != GetCurrentProcessId()))
			return;
		if (record_.trying != choice)
		{
			record_.trying = choice;
			record_.process = GetCurrentProcessId();
			Write();
		}
		pictures_ = 0u;
	}
	void Ran(uint64_t choice) noexcept // once for each picture
	{
		std::scoped_lock lock(mutex_);
		if (choice == 0u || record_.trying != choice || record_.process != GetCurrentProcessId() || ++pictures_ < kPictures)
			return;
		record_.trying = 0u;
		try
		{
			Record::Put(record_.worked, choice);
		}
		catch (...)
		{
		}
		Write();
	}
	// It was refused, or let go of: whatever ends the game now, it isn't that
	void End() noexcept
	{
		std::scoped_lock lock(mutex_);
		EndLocked();
	}
	// As the process ends by itself: another thread may have been stopped with the lock
	void ProcessEnds() noexcept
	{
		if (!mutex_.try_lock())
			return;
		EndLocked();
		mutex_.unlock();
	}

private:
	void AgainLocked(uint64_t choice) noexcept
	{
		if (std::erase(record_.failed, choice) != 0u)
			Write();
	}
	void EndLocked() noexcept
	{
		if (record_.trying == 0u || record_.process != GetCurrentProcessId())
			return;
		record_.trying = 0u;
		Write();
	}
	static bool Alive(uint32_t process) noexcept
	{
		if (process == 0u || process == GetCurrentProcessId())
			return false; // a number that was given out again
		const HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, process);
		const bool alive = h ? WaitForSingleObject(h, 0) == WAIT_TIMEOUT : GetLastError() == ERROR_ACCESS_DENIED;
		if (h)
			CloseHandle(h);
		return alive;
	}
	// The dlls by name, size and time
	static uint64_t Files(const std::filesystem::path& folder)
	{
		uint64_t all = 1u;
		std::error_code error;
		for (std::filesystem::recursive_directory_iterator it(folder, error), end; !error && it != end; it.increment(error))
		{
			std::error_code no;
			std::wstring name = it->path().extension().wstring();
			std::transform(name.begin(), name.end(), name.begin(), [](wchar_t c) { return c >= L'A' && c <= L'Z' ? static_cast<wchar_t>(c + 32) : c; });
			if (name != L".dll" || !it->is_regular_file(no))
				continue;
			uint64_t one = 14695981039346656037u;
			const auto mix = [&](uint64_t v) { one = (one ^ v) * 1099511628211u; };
			for (const wchar_t c : it->path().lexically_relative(folder).wstring())
				mix(static_cast<uint64_t>(c));
			mix(static_cast<uint64_t>(it->file_size(no)));
			mix(static_cast<uint64_t>(it->last_write_time(no).time_since_epoch().count()));
			all += one; // in whatever order they come
		}
		return all;
	}
	std::string Read() const
	{
		std::string text;
		const HANDLE h = CreateFileW(file_.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (h == INVALID_HANDLE_VALUE)
			return text;
		char some[4096];
		DWORD got = 0u;
		if (ReadFile(h, some, sizeof(some), &got, nullptr))
			text.assign(some, got);
		CloseHandle(h);
		return text;
	}
	void Write() noexcept
	{
		if (file_.empty())
			return;
		try
		{
			const std::string text = record_.Text();
			const HANDLE h = CreateFileW(file_.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
			if (h == INVALID_HANDLE_VALUE)
				return;
			DWORD put = 0u;
			WriteFile(h, text.data(), static_cast<DWORD>(text.size()), &put, nullptr); // what ends the process doesn't take this back: Windows has it
			CloseHandle(h);
		}
		catch (...)
		{
		}
	}

	std::mutex mutex_;
	bool opened_ = false;
	std::filesystem::path file_;
	Record record_;
	uint64_t wanted_ = 0u;
	bool seen_ = false;
	uint32_t pictures_ = 0u;
};

} // namespace choice_trial
