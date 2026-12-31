// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Files that are kept for the next start, the compiled pipelines above all. They used to be written when a game shut DLSS-G down, but many a game
// is just closed, and through OptiScaler nobody shuts anything down: then every start compiled everything again. So they are written as soon as
// there is something to keep, by a thread of Windows' own, as the game waits for the one that has made the pipelines.
//
// A file is written beside the old one and takes its place when it is whole. Two processes may want the same one: who comes second waits for its
// turn in MoveRetrying, or leaves it.

#include "FileReplace.h"

#include <Windows.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace WriteSoon
{

// Which of the wishes for one file is the newest: an older one that comes to its turn later must not undo it
class Order
{
public:
	uint64_t Next(const std::wstring& file)
	{
		std::scoped_lock lock(mutex);
		return newest[file] = ++count;
	}
	bool Newest(const std::wstring& file, uint64_t ticket)
	{
		std::scoped_lock lock(mutex);
		const auto it = newest.find(file);
		return it != newest.end() && it->second == ticket;
	}
	std::mutex writing;

private:
	std::mutex mutex;
	std::map<std::wstring, uint64_t> newest;
	uint64_t count = 0u;
};

struct Job
{
	std::wstring file;
	std::vector<uint8_t> bytes;
	uint64_t ticket = 0u;
};

inline Order& Orders()
{
	static Order& orders = *new Order; // never destroyed: a process may end while a thread is at it
	return orders;
}

inline bool Write(const Job& job) noexcept
{
	try
	{
		std::scoped_lock lock(Orders().writing);
		if (!Orders().Newest(job.file, job.ticket))
			return false;
		const std::wstring beside = job.file + L".tmp";
		const HANDLE file = CreateFileW(beside.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (file == INVALID_HANDLE_VALUE)
			return false;
		DWORD written = 0u;
		const bool whole = WriteFile(file, job.bytes.data(), static_cast<DWORD>(job.bytes.size()), &written, nullptr) && written == job.bytes.size();
		CloseHandle(file);
		if (whole && FileReplace::MoveRetrying(beside.c_str(), job.file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
			return true;
		DeleteFileW(beside.c_str());
	}
	catch (...)
	{
	}
	return false;
}

// Before it returns
inline bool Now(const std::filesystem::path& file, std::vector<uint8_t> bytes) noexcept
{
	try
	{
		Job job{ file.wstring(), std::move(bytes) };
		job.ticket = Orders().Next(job.file);
		return Write(job);
	}
	catch (...)
	{
		return false;
	}
}

// By another thread, which holds the mod's dll for as long as it takes
inline void Later(const std::filesystem::path& file, std::vector<uint8_t> bytes) noexcept
{
	try
	{
		struct Handed
		{
			Job job;
			HMODULE module = nullptr;
		};
		auto handed = std::make_unique<Handed>();
		handed->job = { file.wstring(), std::move(bytes) };
		handed->job.ticket = Orders().Next(handed->job.file);
		static const char here = 0;
		if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&here), &handed->module))
			return;
		const HMODULE module = handed->module;
		const PTP_SIMPLE_CALLBACK work = [](PTP_CALLBACK_INSTANCE instance, void* context)
		{
			const std::unique_ptr<Handed> mine(static_cast<Handed*>(context));
			FreeLibraryWhenCallbackReturns(instance, mine->module);
			CallbackMayRunLong(instance);
			Write(mine->job);
		};
		if (TrySubmitThreadpoolCallback(work, handed.get(), nullptr))
			(void)handed.release();
		else
			FreeLibrary(module);
	}
	catch (...)
	{
	}
}

} // namespace WriteSoon
