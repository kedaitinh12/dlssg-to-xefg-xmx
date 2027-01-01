// SPDX-License-Identifier: GPL-3.0-or-later
#include "Report.h"

#include "ReportPolicy.h"
#include "../AmdFlipMeterReg.h"
#include "../Log.h"
#include "../LogDirPolicy.h"
#include "../MfgPort/Sha256.h"
#include "../PeVersion.h"
#include "../WineCompat.h"
#include "../loader/EarlyLoaderCore.h"

#include <Windows.h>
#include <Psapi.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cwchar>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifndef XEFG_BUILD_ID
#define XEFG_BUILD_ID "local"
#endif

namespace
{
	using std::filesystem::path;

	constexpr uint64_t MB = 1u << 20;
	constexpr uint64_t kHead = 2u * MB, kTail = 4u * MB;      // of a log that is longer than both: OptiScaler's can have a few hundred MB
	constexpr uint64_t kDump = 32u * MB;                      // a longer one stays out
	constexpr size_t kDumps = 3u;                             // the newest
	constexpr uint64_t kHashed = 256u * MB, kHashedAll = 1024u * MB;
	constexpr size_t kListed = 2000u;                         // files of one folder

	std::atomic_bool gBusy{ false };
	std::mutex gSaysMutex;
	std::string gSays, gFile;

	void Say(std::string text, std::string file = {})
	{
		std::lock_guard lock(gSaysMutex);
		gSays = std::move(text);
		gFile = std::move(file);
	}

	struct FileAt
	{
		path at;
		uint64_t size = 0u;
		FILETIME when{}; // written the last time
	};

	path Long(const path& p) { return log_dir::ApplyLongPathPrefix(p.wstring()); }

	// The files in a folder whose names fit, the newest first
	std::vector<FileAt> Files(const path& folder, const wchar_t* pattern)
	{
		std::vector<FileAt> files;
		if (folder.empty())
			return files;
		WIN32_FIND_DATAW found{};
		const HANDLE find = FindFirstFileW(Long(folder / pattern).c_str(), &found);
		if (find == INVALID_HANDLE_VALUE)
			return files;
		do
			if (!(found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
				files.push_back({ folder / found.cFileName, static_cast<uint64_t>(found.nFileSizeHigh) << 32u | found.nFileSizeLow, found.ftLastWriteTime });
		while (FindNextFileW(find, &found) && files.size() < kListed);
		FindClose(find);
		std::stable_sort(files.begin(), files.end(), [](const FileAt& a, const FileAt& b) { return CompareFileTime(&a.when, &b.when) > 0; });
		return files;
	}

	// It may be open in the game, which goes on writing it
	struct Opened
	{
		explicit Opened(const path& p)
			: file(CreateFileW(Long(p).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr))
		{
			LARGE_INTEGER s{};
			if (file != INVALID_HANDLE_VALUE && GetFileSizeEx(file, &s))
				size = static_cast<uint64_t>(s.QuadPart);
		}
		~Opened()
		{
			if (file != INVALID_HANDLE_VALUE)
				CloseHandle(file);
		}
		Opened(const Opened&) = delete;
		Opened& operator=(const Opened&) = delete;

		size_t Read(void* to, size_t most)
		{
			DWORD got = 0;
			return ReadFile(file, to, static_cast<DWORD>((std::min)(most, size_t{ 1u } << 30)), &got, nullptr) ? got : 0u;
		}
		bool Read(uint64_t from, uint64_t count, std::string& to)
		{
			LARGE_INTEGER at{};
			at.QuadPart = static_cast<LONGLONG>(from);
			if (file == INVALID_HANDLE_VALUE || !SetFilePointerEx(file, at, nullptr, FILE_BEGIN))
				return false;
			to.resize(static_cast<size_t>(count));
			to.resize(Read(to.data(), to.size()));
			return true;
		}

		HANDLE file;
		uint64_t size = 0u;
	};

	std::string When(const FILETIME& t)
	{
		FILETIME here{};
		SYSTEMTIME s{};
		if (!FileTimeToLocalFileTime(&t, &here) || !FileTimeToSystemTime(&here, &s))
			return "?";
		return std::format("{:04}-{:02}-{:02} {:02}:{:02}", s.wYear, s.wMonth, s.wDay, s.wHour, s.wMinute);
	}

	std::wstring Lower(std::wstring text)
	{
		CharLowerBuffW(text.data(), static_cast<DWORD>(text.size()));
		return text;
	}

	std::string In(UINT codePage, const std::wstring& text)
	{
		const int size = WideCharToMultiByte(codePage, 0, text.data(), static_cast<int>(text.size()), nullptr, 0, nullptr, nullptr);
		std::string out(static_cast<size_t>((std::max)(size, 0)), '\0');
		WideCharToMultiByte(codePage, 0, text.data(), static_cast<int>(text.size()), out.data(), size, nullptr, nullptr);
		return out;
	}

	std::wstring Environment(const wchar_t* name)
	{
		std::wstring value(32767u, L'\0');
		value.resize((std::min)(static_cast<size_t>(GetEnvironmentVariableW(name, value.data(), static_cast<DWORD>(value.size()))), value.size()));
		return value;
	}

	// Who plays, and on what. Written as they are, large and small, as logs and Windows have them in any of these, in UTF-8 and in the code page of this Windows
	struct Names
	{
		std::vector<std::string> bytes;
		std::vector<std::u16string> wide;

		Names()
		{
			// On Linux the player is who Wine runs for, and Windows' player is "steamuser"
			for (const wchar_t* const of : { L"USERNAME", L"COMPUTERNAME", L"USERPROFILE", L"USERDOMAIN", L"WINEHOMEDIR" })
			{
				std::wstring name = Environment(of);
				while (!name.empty() && (name.back() == L'\\' || name.back() == L'/'))
					name.pop_back();
				if (const size_t slash = name.find_last_of(L"\\/"); slash != std::wstring::npos)
					name.erase(0u, slash + 1u);
				if (name.empty())
					continue;
				std::wstring large = name;
				CharUpperBuffW(large.data(), static_cast<DWORD>(large.size()));
				for (const std::wstring& as : { name, large, Lower(name) })
				{
					Add(bytes, In(CP_UTF8, as));
					Add(bytes, In(CP_ACP, as));
					Add(wide, std::u16string(as.begin(), as.end()));
				}
			}
		}

		// Windows' own editor can have saved an ini with two bytes for a letter
		std::string Without(std::string text) const
		{
			if (!text.starts_with("\xFF\xFE"))
				return xemfg_report::WithoutNames(std::move(text), bytes);
			xemfg_report::WriteOverNames(text, bytes, wide);
			return text;
		}

	private:
		template <class Text> static void Add(std::vector<Text>& to, Text name)
		{
			if (std::find(to.begin(), to.end(), name) == to.end())
				to.push_back(std::move(name));
		}
	};

	// ---- What the machine is --------------------------------------------------------------------------------------------------------------

	std::string Registry(HKEY key, const wchar_t* name)
	{
		std::wstring value;
		return AmdFlipMeterReg::ReadRegString(key, name, value) ? In(CP_UTF8, value) : std::string();
	}

	// By the registry: what DXGI says of a card can be what OptiScaler makes of it for the game
	std::string Cards()
	{
		std::string lines;
		HKEY all = nullptr;
		if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, AmdFlipMeterReg::kDisplayClassPath, 0, KEY_READ, &all) != ERROR_SUCCESS)
			return lines;
		wchar_t name[64]{};
		for (DWORD i = 0u, length = static_cast<DWORD>(std::size(name)); RegEnumKeyExW(all, i, name, &length, nullptr, nullptr, nullptr, nullptr) != ERROR_NO_MORE_ITEMS;
			 ++i, length = static_cast<DWORD>(std::size(name)))
		{
			HKEY card = nullptr;
			if (!AmdFlipMeterReg::IsFourDigitSubkey({ name, length }) || RegOpenKeyExW(all, name, 0, KEY_READ, &card) != ERROR_SUCCESS)
				continue;
			const std::string is = Registry(card, L"DriverDesc"), driver = Registry(card, L"DriverVersion"), date = Registry(card, L"DriverDate"),
				adrenalin = Registry(card, L"RadeonSoftwareVersion"), id = Registry(card, L"MatchingDeviceId");
			RegCloseKey(card);
			if (is.empty() && driver.empty())
				continue;
			lines += std::format("{:<18}{}, driver {}", "Graphics card", is.empty() ? "?" : is, driver.empty() ? "?" : driver);
			if (const std::string known = is.find("NVIDIA") != std::string::npos ? xemfg_report::NvidiasNumber(driver) : std::string(); !known.empty())
				lines += " (" + known + ")";
			if (!date.empty())
				lines += " of " + date;
			if (!adrenalin.empty())
				lines += ", Adrenalin " + adrenalin;
			if (!id.empty())
				lines += ", " + id;
			lines += "\n";
		}
		RegCloseKey(all);
		return lines;
	}

	std::string System()
	{
		std::string line;
		HKEY key = nullptr;
		if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", 0, KEY_READ, &key) == ERROR_SUCCESS)
		{
			const std::string build = Registry(key, L"CurrentBuild"), called = Registry(key, L"DisplayVersion");
			uint32_t revision = 0u;
			AmdFlipMeterReg::ReadRegDword(key, L"UBR", revision);
			RegCloseKey(key);
			line = std::format("Windows {} {}, build {}.{}", std::atoi(build.c_str()) >= 22000 ? "11" : "10", called, build, revision); // its own name there is "Windows 10" on both
		}
		if (WineCompat::IsWineOrProton())
		{
			const auto version = reinterpret_cast<const char*(CDECL*)()>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version")));
			line += std::format("{}Wine or Proton {}", line.empty() ? "" : ", by ", version ? version() : "");
		}
		return line;
	}

	// The environment variables that this mod, DXVK, VKD3D or Proton go by
	std::string Variables()
	{
		std::string lines;
		wchar_t* const all = GetEnvironmentStringsW();
		for (const wchar_t* one = all; one && *one; one += std::wcslen(one) + 1u)
			for (const std::wstring_view begins : { L"XEFG_", L"DLSSG_TO_XEFG_", L"XEMFG_", L"DXVK_", L"VKD3D_", L"PROTON_", L"WINEDLLOVERRIDES" })
				if (std::wstring_view(one).starts_with(begins))
					lines += "  " + In(CP_UTF8, one) + "\n";
		if (all)
			FreeEnvironmentStringsW(all);
		return lines;
	}

	// ---- files.txt ---------------------------------------------------------------------------------------------------------------------------

	class Table
	{
	public:
		explicit Table(path game) : game(Lower(game.wstring() + L"\\")), windows(260u, L'\0')
		{
			windows.resize((std::min)(GetWindowsDirectoryW(windows.data(), static_cast<UINT>(windows.size())), static_cast<UINT>(windows.size())));
			windows = Lower(windows + L"\\");
			text = "SHA-256, size, when it was written, version, file. <game> is the folder of the program.\n"
				"Without a SHA-256: Windows' own, longer than 256 MB, or after the first GB of all files.\n";
		}

		void Head(const char* title) { text += std::format("\n{}\n", title); }

		void Add(const FileAt& f, const std::string& version = {})
		{
			const std::wstring lower = Lower(f.at.wstring());
			if (std::find(seen.begin(), seen.end(), lower) != seen.end())
				return;
			seen.push_back(lower);
			const bool own = lower.starts_with(windows) && lower.find(L"\\driverstore\\") == std::wstring::npos; // a driver's are told apart by it
			std::string name = Log::PathToUtf8(f.at);
			if (lower.starts_with(game))
				name = "<game>\\" + Log::PathToUtf8(f.at.wstring().substr(game.size()));
			text += std::format("{:<64} {:>11}  {}  {:<17} {}\n", own ? "-" : Sum(f), f.size, When(f.when), version.empty() ? "-" : version, name);
		}

		std::string text;

	private:
		std::string Sum(const FileAt& f)
		{
			if (f.size > kHashed || hashed + f.size > kHashedAll)
				return "-";
			Opened file(f.at);
			if (file.file == INVALID_HANDLE_VALUE)
				return "-";
			sha256_util::Hasher hasher;
			buffer.resize(1u << 20);
			for (size_t got; (got = file.Read(buffer.data(), buffer.size())) != 0u; hashed += got)
				if (!hasher.Update(buffer.data(), got))
					return "-";
			sha256_util::Digest digest{};
			return hasher.Finish(digest) ? sha256_util::LowerHex(digest) : "-";
		}

		std::wstring game, windows;
		std::vector<std::wstring> seen;
		std::vector<uint8_t> buffer;
		uint64_t hashed = 0u;
	};

	path PathOf(HMODULE module)
	{
		std::wstring name(32768u, L'\0');
		name.resize(GetModuleFileNameW(module, name.data(), static_cast<DWORD>(name.size() - 1u)));
		return name;
	}

	HMODULE ThisModule(DWORD flags)
	{
		HMODULE module = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | flags, reinterpret_cast<LPCWSTR>(&ThisModule), &module);
		return module;
	}

	void Loaded(Table& table)
	{
		std::vector<HMODULE> modules(1024u);
		DWORD needed = 0;
		if (!EnumProcessModules(GetCurrentProcess(), modules.data(), static_cast<DWORD>(modules.size() * sizeof(HMODULE)), &needed))
			return;
		modules.resize((std::min)(modules.size(), static_cast<size_t>(needed / sizeof(HMODULE))));
		for (const HMODULE one : modules)
		{
			HMODULE held = nullptr; // or it could go while it is looked at
			if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(one), &held))
				continue;
			FileAt f{ PathOf(held) };
			const std::string version = PeVersion::QueryModuleFileVersionString(held);
			FreeLibrary(held);
			WIN32_FILE_ATTRIBUTE_DATA about{};
			if (GetFileAttributesExW(Long(f.at).c_str(), GetFileExInfoStandard, &about))
			{
				f.size = static_cast<uint64_t>(about.nFileSizeHigh) << 32u | about.nFileSizeLow;
				f.when = about.ftLastWriteTime;
			}
			table.Add(f, version == "unknown" ? std::string() : version);
		}
	}

	// A copy of the package in which a folder is missing or of another version is a usual reason for trouble
	void Below(Table& table, const path& folder, size_t& left)
	{
		std::error_code error;
		for (std::filesystem::recursive_directory_iterator it(folder, std::filesystem::directory_options::skip_permission_denied, error), end; !error && it != end && left != 0u; it.increment(error))
		{
			std::error_code unknown;
			WIN32_FILE_ATTRIBUTE_DATA about{};
			if (!it->is_regular_file(unknown) || !GetFileAttributesExW(Long(it->path()).c_str(), GetFileExInfoStandard, &about))
				continue;
			table.Add({ it->path(), static_cast<uint64_t>(about.nFileSizeHigh) << 32u | about.nFileSizeLow, about.ftLastWriteTime });
			--left;
		}
	}

	// ---- The zip -----------------------------------------------------------------------------------------------------------------------------

	struct Pack
	{
		Names names;
		xemfg_report::Zip zip;
		std::string in, out; // lines of the report: what is in it, and what isn't
		std::vector<std::wstring> taken;
		size_t writtenOver = 0u, dumps = 0u;

		void Line(const std::string& name, const FileAt& f, std::string_view more = {})
		{
			in += std::format("  {}, {} of {}{}\n", name, xemfg_report::SizeOf(f.size), When(f.when), more);
		}
		bool Fresh(const path& p)
		{
			const std::wstring lower = Lower(p.wstring());
			if (std::find(taken.begin(), taken.end(), lower) != taken.end())
				return false;
			taken.push_back(lower);
			return true;
		}
		void Text(const char* folder, FileAt f)
		{
			if (!Fresh(f.at))
				return;
			const std::string name = folder + Log::PathToUtf8(f.at.filename());
			Opened file(f.at);
			f.size = (std::max)(f.size, file.size); // of one that is being written, its folder still says what it had when it was opened
			std::string text, tail;
			if (file.size > kHead + kTail)
			{
				if (!file.Read(0u, kHead, text) || !file.Read(file.size - kTail, kTail, tail))
					return Out(f, "it couldn't be read");
				text = xemfg_report::BothEnds(std::move(text), std::move(tail), file.size);
				Line(name, f, ": its beginning and its end");
			}
			else
			{
				if (!file.Read(0u, file.size, text))
					return Out(f, "it couldn't be read");
				Line(name, f);
			}
			zip.Add(names.Without(name), names.Without(std::move(text)));
		}
		void Dump(const FileAt& f)
		{
			if (!Fresh(f.at))
				return;
			if (dumps == kDumps)
				return Out(f, "there are newer ones");
			if (f.size > kDump)
				return Out(f, "it's too long");
			std::string dump;
			if (!Opened(f.at).Read(0u, f.size, dump) || !dump.starts_with("MDMP"))
				return Out(f, "it isn't whole");
			writtenOver += xemfg_report::WriteOverNames(dump, names.bytes, names.wide);
			const std::string name = "dumps/" + Log::PathToUtf8(f.at.filename());
			zip.Add(names.Without(name), dump);
			Line(name, f);
			++dumps;
		}
		void Out(const FileAt& f, std::string_view why) { out += std::format("  {}, {} of {}: {}\n", Log::PathToUtf8(f.at), xemfg_report::SizeOf(f.size), When(f.when), why); }
	};

	void Make(const std::string& menu)
	{
		const path folder = Log::ResolveLogDir();
		if (folder.empty())
			return Say("no report: there is no folder that the mod can write to");
		SYSTEMTIME now{};
		GetLocalTime(&now);
		Log::Info("report: the menu's button was pressed"); // what stands below it in the log came after this

		const path dll = PathOf(ThisModule(GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT)), mod = dll.parent_path(), program = PathOf(nullptr), game = program.parent_path();
		path ini = EarlyLoader::ResolveOptiScalerIniFromMainDll(dll);
		std::error_code error;
		if (!std::filesystem::exists(ini, error) && std::filesystem::exists(game / L"OptiScaler.ini", error))
			ini = game / L"OptiScaler.ini";
		const path root = ini.parent_path();

		Say("the report: the checksums of the files");
		Table table(game);
		table.Head("Loaded in the program, in this order");
		Loaded(table);
		table.Head("Beside them");
		for (const path& in : { mod, root, root / L"plugins", game })
			for (const wchar_t* const kind : { L"*.dll", L"*.asi", L"*.exe" })
				for (const FileAt& f : Files(in, kind))
					table.Add(f);
		size_t left = kListed;
		for (const wchar_t* const in : { L"xefg_mfg_programs", L"rr" })
			Below(table, mod / in, left);

		Say("the report: the logs");
		Pack pack;
		for (const path& in : { folder, mod })
		{
			for (const wchar_t* const ending : { L".log", L".previous.log" })
				for (const FileAt& f : Files(in, (dll.stem().wstring() + ending).c_str()))
					pack.Text("mod/", f);
			for (const wchar_t* const name : { L"dlssg_to_xefg*.log", L"dlssg_to_xefg_measure*.txt", L"dlssg_to_xefg_ab*", L"dlssg_to_xefg_frame_timing.tsv", L"dlssg_to_xefg_wmma_layers.txt" })
				for (const FileAt& f : Files(in, name))
					pack.Text("mod/", f);
		}
		for (const FileAt& f : Files(mod / L"xefg_mfg_programs", L"build_id.txt"))
			pack.Text("mod/xefg_mfg_programs/", f);

		const std::vector<FileAt> inis = Files(root, ini.filename().c_str());
		for (const FileAt& f : inis)
			pack.Text("OptiScaler/", f);
		if (!inis.empty())
		{
			const auto section = EarlyLoader::ParseIniSection(ini, "Log");
			const auto value = [&section](const char* key) { const auto it = section.entries.find(key); return it == section.entries.end() ? std::string() : it->second; };
			const xemfg_report::OptiScalersLog log(value("logtofile"), value("logfilename"));
			const path place = log.folder.empty() ? root : path(std::u8string(log.folder.begin(), log.folder.end()));
			const std::wstring stem = path(std::u8string(log.stem.begin(), log.stem.end())).wstring();
			std::vector<FileAt> logs = Files(place, (stem + L".log").c_str());
			for (const FileAt& f : Files(place, (stem + L"_*.log").c_str())) // one for every start
				if (logs.empty() || CompareFileTime(&f.when, &logs[0].when) > 0)
					logs.assign(1u, f);
			for (const FileAt& f : logs)
				pack.Text("OptiScaler/", f);
			if (!log.on)
				pack.out += "  OptiScaler writes no log now: LogToFile=true below [Log] in OptiScaler.ini turns it on\n";
			for (const FileAt& f : Files(place, L"OptiScaler_*.dmp"))
				pack.Out(f, "OptiScaler's own, with all of the game's variables in it. Send it only to somebody who asks for it");
		}
		for (const path& in : { root, game })
			for (const wchar_t* const name : { L"XeMFG-Standalone.ini", L"XeMFG-*.log" })
				for (const FileAt& f : Files(in, name))
					pack.Text("standalone/", f);

		Say("the report: the dumps");
		for (const FileAt& f : Files(folder, L"dlssg_to_xefg_*.dmp"))
			pack.Dump(f);
		if (std::filesystem::is_directory(folder / L"recordings", error))
			pack.out += "  the folder \"recordings\" beside the log: its files show what was on the screen, and are a few hundred MB\n";

		std::string text = "XeMFG, a report\n\n";
		const auto line = [&text](const char* name, const std::string& is) {
			if (!is.empty())
				text += std::format("{:<18}{}\n", name, is);
		};
		line("When", std::format("{:04}-{:02}-{:02} {:02}:{:02}", now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute));
		PeVersion::FileVersion version{};
		line("Program", Log::PathToUtf8(program.filename()) + (PeVersion::QueryModuleFileVersion(GetModuleHandleW(nullptr), version) ? " " + PeVersion::Format(version) : ""));
		line("The mod", std::format("{}, build {} of {}", Log::PathToUtf8(dll.filename()), XEFG_BUILD_ID, __DATE__));
		line("The start before", Log::PreviousSessionUnclean() ? "ended by a crash, a freeze or from outside" : "ended as it should, or there was none");
		if (!Log::IsEnabled())
			line("Logging", "off in the menu: the mod's log says nothing of this start");
		line("System", System());
		text += Cards();
		if (const std::string set = Variables(); !set.empty())
			text += "\nSet by the environment\n" + set;
		text += "\nWhat the menu says\n";
		for (size_t at = 0u; at < menu.size();)
		{
			const size_t end = (std::min)(menu.find('\n', at), menu.size());
			text += "  " + menu.substr(at, end - at) + "\n";
			at = end + 1u;
		}
		text += "\nWhat is in here\n  files.txt: version and SHA-256 of what is loaded, and of the mod's files\n" + pack.in;
		if (!pack.out.empty())
			text += "\nWhat isn't\n" + pack.out;
		text += "\nNames\n  The names of the player and of the computer are taken out of these texts, where \"player\" stands for them.\n";
		if (pack.dumps != 0u)
			text += std::format("  In the dumps they are written over with x, in {} places. A dump has the stacks of the game's threads: something else of the\n"
				"  player's that the game had there, as the name of an account, can still be in it.\n", pack.writtenOver);

		Say("the report: it's being written");
		pack.zip.Add("files.txt", pack.names.Without(std::move(table.text)));
		pack.zip.Add("report.txt", pack.names.Without(std::move(text)));
		const std::string all = pack.zip.Finish();
		const path file = folder / std::format(L"XeMFG-Report-{:04}{:02}{:02}-{:02}{:02}{:02}.zip", now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond);
		path part = file;
		part += L".part"; // whole or not at all: the game can end meanwhile
		std::ofstream to(Long(part), std::ios::binary);
		to.write(all.data(), static_cast<std::streamsize>(all.size()));
		to.close();
		if (!to || !MoveFileExW(Long(part).c_str(), Long(file).c_str(), MOVEFILE_REPLACE_EXISTING))
		{
			const DWORD why = GetLastError();
			DeleteFileW(Long(part).c_str());
			Log::Warn("report: it couldn't be written, error {}", why);
			return Say("no report: it couldn't be written beside the log");
		}
		Log::Info("report: {}, {} bytes, {} dumps", Log::PathToUtf8(file.filename()), all.size(), pack.dumps);
		Say(std::format("the report is written, {}: {}", xemfg_report::SizeOf(all.size()), Log::PathToUtf8(file)), Log::PathToUtf8(file));
	}
}

void report::Start(std::string menu)
{
	if (gBusy.exchange(true))
		return;
	try
	{
		const HMODULE self = ThisModule(0u); // the dll stays until that is through
		std::thread([menu = std::move(menu), self]() mutable {
			SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
			try
			{
				Make(menu);
			}
			catch (...)
			{
				Say("no report: something went wrong on the way");
			}
			menu = {};
			gBusy = false;
			if (self)
				FreeLibraryAndExitThread(self, 0u);
		}).detach();
	}
	catch (...)
	{
		gBusy = false;
	}
}

bool report::Busy() { return gBusy.load(std::memory_order_relaxed); }

std::string report::Status()
{
	std::lock_guard lock(gSaysMutex);
	return gSays;
}

std::string report::File()
{
	std::lock_guard lock(gSaysMutex);
	return gFile;
}
