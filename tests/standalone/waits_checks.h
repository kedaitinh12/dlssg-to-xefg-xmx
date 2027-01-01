// SPDX-License-Identifier: GPL-3.0-or-later
//
// OneMorePicture with Windows' own swap chains: a game that waits for its swap chain before each picture, as its number of pictures on their way says. While
// the standalone holds it back it may have one more, and behind that it has its own number again, and no more of them than before: what is left in the object
// that it waits for is counted. In Vulkan the driver of vulkan_driver.h says which picture was waited for.
// Included by standalone_test.cpp, behind the games.

namespace waits_checks
{
class Waiter
{
public:
	bool Open(IDXGISwapChain* of)
	{
		if (!of || FAILED(of->QueryInterface(IID_PPV_ARGS(&chain))))
			return false;
		object = chain->GetFrameLatencyWaitableObject();
		return object != nullptr;
	}
	~Waiter() { Close(); }
	void Close() // before the game lets go of its swap chain
	{
		if (object)
			CloseHandle(object);
		object = nullptr;
		chain.Reset();
	}
	// What such a game does before each picture
	void Before()
	{
		if (object && WaitForSingleObject(object, 1000u) != WAIT_OBJECT_0)
			++inVain;
	}
	UINT Most() const // as the game gets to know it
	{
		UINT most = 0u;
		return SUCCEEDED(chain->GetMaximumFrameLatency(&most)) ? most : 0u;
	}
	bool Ask(UINT most) const { return SUCCEEDED(chain->SetMaximumFrameLatency(most)); }
	// How many pictures the game could begin now without one being taken. The pictures of before are, after that time
	template <class Show>
	int Free(Show&& show)
	{
		Sleep(300u); // the host has to go on for the front within half a second
		int n = 0;
		while (n < 20 && WaitForSingleObject(object, 0u) == WAIT_OBJECT_0)
			++n;
		for (int i = 0; i < n; ++i) // and they're used
		{
			show();
			Sleep(20u);
		}
		return n;
	}
	int inVain = 0;

private:
	ComPtr<IDXGISwapChain2> chain;
	HANDLE object = nullptr;
};

inline double LimitMs(HWND window, double frames) // as HostSettings.h's MinimumInterval. 0: the display's rate isn't known
{
	MONITORINFOEXW info{};
	info.cbSize = sizeof(info);
	DEVMODEW mode{};
	mode.dmSize = sizeof(mode);
	if (!GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &info) || !EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode) ||
		mode.dmDisplayFrequency < 20u || mode.dmDisplayFrequency > 1000u)
		return 0.0;
	const double hz = static_cast<double>(mode.dmDisplayFrequency);
	return 1000.0 * frames / (hz - hz * hz / 3600.0);
}

constexpr char kGiven[] = "it may have one more on its way, 2 instead of 1", kBack[] = "it has its own number of pictures on their way again, 1", kTaken[] = "what was given to the game is taken back",
	kAsked[] = "the game wants up to 3 pictures on their way by itself now";

// The key that turns the frames off and on. False: the window hasn't got the keyboard
template <class Until>
bool Press(HWND window, Until&& until)
{
	SetForegroundWindow(window);
	if (GetForegroundWindow() != window)
		return false;
	INPUT in{};
	in.type = INPUT_KEYBOARD;
	in.ki.wVk = VK_END;
	SendInput(1, &in, sizeof(in));
	const double held = Now() + 200.0;
	until(400.0, [&] { return Now() > held; });
	in.ki.dwFlags = KEYEVENTF_KEYUP;
	SendInput(1, &in, sizeof(in));
	return true;
}

// How often the game was given one more, and how often it had its own number back, once it has had one more for a second and a half. On a slow machine the host's
// first frames can stop for half a second, and the game isn't covered, nor held back, in between
struct Changes
{
	size_t gives = 0u, backs = 0u;
	template <class Count, class Until>
	bool Settle(Count&& count, Until&& until)
	{
		double since = 0.0;
		return until(30000.0, [&] {
			if (const size_t given = count(kGiven), back = count(kBack); given != gives || back != backs || since == 0.0)
			{
				gives = given;
				backs = back;
				since = Now();
			}
			return gives == backs + 1u && Now() - since > 1500.0;
		});
	}
};

// log: of the front. show: one picture, without waiting for the swap chain. slowly: so many pictures, all of them too late for the limit to hold them, where
// it's the limit that holds the game
template <class Log, class Until, class Play, class Show, class Slowly>
void Run(HWND window, Waiter& waiter, Log&& log, Until&& until, Play&& play, Show&& show, Slowly&& slowly, bool byLimit)
{
	const auto count = [&](const char* text) { return Count(log(), text); };
	const auto numbers = [&](int free) { return "the game is told " + std::to_string(waiter.Most()) + ", " + std::to_string(free) + " are free"; };
	Check("the log says how many pictures the game can have on their way", count("the game can wait until fewer than 1 pictures are on their way") == 1u);
	Changes changes;
	size_t &gives = changes.gives, &backs = changes.backs;
	const bool given = changes.Settle(count, until);
	int free = given ? waiter.Free(show) : -1;
	Check("a game that is held back may have one more picture on its way", given && count(kGiven) == gives && free == 2 && waiter.Most() == 1u, numbers(free));
	if (!given)
		return;
	// A game that sets its number again and again
	const bool set = waiter.Ask(1u) && play(6) && waiter.Ask(1u) && play(6);
	free = waiter.Free(show);
	Check("the game setting its own number again changes nothing", set && free == 2 && waiter.Most() == 1u && count(kGiven) == gives, numbers(free));

	// A scene that is too much for the machine: the limit is still there, and holds nothing
	if (byLimit)
	{
		const bool own = slowly(150) && count(kBack) == ++backs && count(kTaken) == backs;
		free = waiter.Free(show);
		Check("it has its own number again when the limit holds none of its pictures", own && free == 1 && waiter.Most() == 1u && count(kGiven) == gives, numbers(free));
		const bool more = until(30000.0, [&] { return count(kGiven) > gives; });
		free = waiter.Free(show);
		Check("and one more when it does", more && count(kGiven) == ++gives && free == 2 && waiter.Most() == 1u, numbers(free));
	}

	if (!Press(window, until))
	{
		NotRun("it has its own number again when it isn't held any more", "the window can't have the focus here");
		return;
	}
	++backs;
	const bool back = until(5000.0, [&] { return count(kTaken) >= backs; }) && play(4);
	free = waiter.Free(show);
	Check("it has its own number again when it isn't held any more", back && count(kBack) == backs && count(kTaken) == backs && free == 1 && waiter.Most() == 1u, numbers(free));
	Press(window, until);
	++gives;
	const bool again = until(30000.0, [&] { return count(kGiven) >= gives; });
	free = waiter.Free(show);
	Check("and one more when it is held again", again && free == 2 && waiter.Most() == 1u, numbers(free));

	// The game wants more by itself: that is its own, and stays when it isn't held any more
	const bool asked = waiter.Ask(3u) && count(kAsked) == 1u && play(8);
	free = waiter.Free(show);
	Check("a number that the game sets by itself is left alone", asked && free == 3 && waiter.Most() == 3u && count(kGiven) == gives, numbers(free));
	Press(window, until);
	const bool off = until(5000.0, [&] { return count("host: turned off") >= 2u; }) && play(8);
	free = waiter.Free(show);
	Check("and stays when it isn't held any more", off && free == 3 && waiter.Most() == 3u && count(kBack) == backs, numbers(free));
	Check("the game never waited in vain", waiter.inVain == 0, std::to_string(waiter.inVain) + " times");
}
} // namespace waits_checks
