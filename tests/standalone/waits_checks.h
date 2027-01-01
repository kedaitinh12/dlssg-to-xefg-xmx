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

// A game that needs that share of the limit for a picture, and waits for its swap chain before each. How far apart its pictures are then, and how unevenly they
// come. Only said: the display and the processor are the machine's. show: another picture each time, as the same one again isn't held for as long
template <class Show>
void Measure(const char* name, Waiter& waiter, double limit, double share, Show&& show)
{
	const double needs = limit * share;
	constexpr int kPictures = 240, kFrom = 40;
	double last = 0.0, sum = 0.0, squares = 0.0, waited = 0.0;
	int late = 0;
	for (int i = 0; i < kPictures; ++i)
	{
		MSG m{};
		while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE))
			DispatchMessageW(&m);
		const double before = Now();
		waiter.Before();
		const double began = Now();
		WaitTill(began + needs);
		show();
		const double now = Now(), apart = now - last;
		last = now;
		if (i <= kFrom)
			continue;
		waited += began - before;
		sum += apart;
		squares += apart * apart;
		late += apart > limit * 1.05;
	}
	const double n = kPictures - kFrom - 1, mean = sum / n;
	std::printf("%s: a game that needs %.1f ms shows a picture every %.2f ms, off by %.2f ms, %d of %.0f late, and waits %.2f ms for its swap chain. The limit is %.2f ms\n",
		name, needs, mean, std::sqrt((std::max)(squares / n - mean * mean, 0.0)), late, n, waited / n, limit);
	std::fflush(stdout);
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

// log: of the front. show: one picture, without waiting for the swap chain
template <class Log, class Until, class Play, class Show>
void Run(HWND window, Waiter& waiter, Log&& log, Until&& until, Play&& play, Show&& show)
{
	const auto count = [&](const char* text) { return Count(log(), text); };
	const auto numbers = [&](int free) { return "the game is told " + std::to_string(waiter.Most()) + ", " + std::to_string(free) + " are free"; };
	Check("the log says how many pictures the game can have on their way", count("the game can wait until fewer than 1 pictures are on their way") == 1u);
	const bool given = until(30000.0, [&] { return count(kGiven) >= 1u; });
	int free = given ? waiter.Free(show) : -1;
	Check("a game that is held back may have one more picture on its way", given && count(kGiven) == 1u && free == 2 && waiter.Most() == 1u, numbers(free));
	if (!given)
		return;
	// A game that sets its number again and again
	const bool set = waiter.Ask(1u) && play(6) && waiter.Ask(1u) && play(6);
	free = waiter.Free(show);
	Check("the game setting its own number again changes nothing", set && free == 2 && waiter.Most() == 1u && count(kGiven) == 1u, numbers(free));

	if (!Press(window, until))
	{
		NotRun("it has its own number again when it isn't held any more", "the window can't have the focus here");
		return;
	}
	const bool back = until(5000.0, [&] { return count(kTaken) >= 1u; }) && play(4);
	free = waiter.Free(show);
	Check("it has its own number again when it isn't held any more", back && count(kBack) == 1u && count(kTaken) == 1u && free == 1 && waiter.Most() == 1u, numbers(free));
	Press(window, until);
	const bool again = until(30000.0, [&] { return count(kGiven) >= 2u; });
	free = waiter.Free(show);
	Check("and one more when it is held again", again && free == 2 && waiter.Most() == 1u, numbers(free));

	// The game wants more by itself: that is its own, and stays when it isn't held any more
	const bool asked = waiter.Ask(3u) && count(kAsked) == 1u && play(8);
	free = waiter.Free(show);
	Check("a number that the game sets by itself is left alone", asked && free == 3 && waiter.Most() == 3u && count(kGiven) == 2u, numbers(free));
	Press(window, until);
	const bool off = until(5000.0, [&] { return count("host: turned off") >= 2u; }) && play(8);
	free = waiter.Free(show);
	Check("and stays when it isn't held any more", off && free == 3 && waiter.Most() == 3u && count(kBack) == 1u, numbers(free));
	Check("the game never waited in vain", waiter.inVain == 0, std::to_string(waiter.inVain) + " times");
}
} // namespace waits_checks
