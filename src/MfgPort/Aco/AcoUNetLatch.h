#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Remembers a game that crashed while ACO's kernels were new to it (CrashLatchPolicy.h): a file in %LOCALAPPDATA%\dlssg-to-xefg, there from the first of
// their pipelines until they have run for a while, or the game shuts down. With them off nothing is read or written. Only wmma_route.cpp includes it.

#include "../CrashLatchPolicy.h"

#include <Windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>

namespace xefg_aco
{

class Latch
{
public:
	explicit Latch(const wchar_t* file = L"aco_unet_crash_latch.txt") noexcept : file_(file) {}
	void For(const LUID& adapter, uint32_t deviceId) noexcept
	{
		std::scoped_lock lock(mutex_);
		adapter_ = adapter;
		deviceId_ = deviceId;
	}

	// False: the last game that tried crashed, and it's too early to try again. force: XEFG_ACO_UNET_FORCE=1, or the player asked for it by hand
	bool Begin(bool force) noexcept
	{
		std::scoped_lock lock(mutex_);
		if (armed_)
			return true;
		try
		{
			using namespace xefg_crash_latch;
			CrashLatchRecord stored;
			if (std::ifstream in(Path()); in.is_open())
				stored = ParseCrashLatchRecord(std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()));
			const CrashLatchKey key{ std::string(__DATE__) + " " + __TIME__, deviceId_, Driver(adapter_) };
			if (session_.Begin(stored, key, force) == CrashLatchDecision::LatchedOff)
			{
				session_.CountFallback([this](const CrashLatchRecord& r) { Write(r); });
				return false;
			}
			Write(session_.Arm());
			armed_ = true;
		}
		catch (...)
		{
		}
		return true;
	}

	// Once Begin was true: whether a game crashed on them before, and this is another try
	bool Retries() noexcept
	{
		using xefg_crash_latch::CrashLatchDecision;
		std::scoped_lock lock(mutex_);
		return armed_ && (session_.decision == CrashLatchDecision::ForceOverride || session_.decision == CrashLatchDecision::AutoRetry);
	}

	void End() noexcept
	{
		std::scoped_lock lock(mutex_);
		if (!armed_)
			return;
		armed_ = false;
		try
		{
			std::error_code ec;
			std::filesystem::remove(Path(), ec);
		}
		catch (...)
		{
		}
	}

private:
	std::filesystem::path Path() const
	{
		wchar_t folder[MAX_PATH]{};
		const DWORD n = ::GetEnvironmentVariableW(L"LOCALAPPDATA", folder, MAX_PATH);
		if (n == 0u || n >= MAX_PATH)
			return {};
		const auto path = std::filesystem::path(folder) / L"dlssg-to-xefg";
		std::error_code ec;
		std::filesystem::create_directories(path, ec);
		return path / file_;
	}
	void Write(const xefg_crash_latch::CrashLatchRecord& record) const
	{
		if (const auto path = Path(); !path.empty())
			std::ofstream(path, std::ios::trunc) << xefg_crash_latch::FormatCrashLatchRecord(record);
	}
	static std::string Driver(const LUID& adapter)
	{
		Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
		Microsoft::WRL::ComPtr<IDXGIAdapter1> card;
		LARGE_INTEGER version{};
		if (FAILED(::CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()))) || FAILED(factory->EnumAdapterByLuid(adapter, IID_PPV_ARGS(card.GetAddressOf()))) ||
			FAILED(card->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version)))
			return "unknown";
		return xefg_crash_latch::FormatDriverVersion(static_cast<uint64_t>(version.QuadPart));
	}

	const wchar_t* const file_;
	std::mutex mutex_;
	xefg_crash_latch::CrashLatchSession session_;
	LUID adapter_{};
	uint32_t deviceId_ = 0u;
	bool armed_ = false;
};

} // namespace xefg_aco
