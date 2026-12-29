// SPDX-License-Identifier: GPL-3.0-or-later
#include "Outside.h"

#include "OutsidePolicy.h"
#include "../front/Bridge11.h"

#include <d3d11_4.h>
#include <dwmapi.h>
#include <dxgi1_6.h>
#include <shellapi.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Foundation.Metadata.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>

#include <atomic>
#include <chrono>
#include <cwchar>
#include <iterator>
#include <string>

using Microsoft::WRL::ComPtr;
namespace capture = winrt::Windows::Graphics::Capture;
namespace directx = winrt::Windows::Graphics::DirectX;

namespace xemfg_standalone
{
namespace
{
constexpr UINT kTray = WM_APP + 1u;
constexpr int kStartKey = 1, kMenuKey = 2; // of RegisterHotKey
constexpr UINT_PTR kQuit = 1u;
constexpr LONG_PTR kThrough = WS_EX_TRANSPARENT | WS_EX_NOACTIVATE; // the mouse and the keyboard are the game's

Block* gBlock = nullptr; // there from the first picture on

bool Has(const wchar_t* type, const wchar_t* property) noexcept
{
	try
	{
		return winrt::Windows::Foundation::Metadata::ApiInformation::IsPropertyPresent(type, property);
	}
	catch (...)
	{
		return false;
	}
}

// The pictures of a window, from Windows
class WindowPictures
{
public:
	// Throws what Windows has against it
	void Start(HWND window, ID3D11Device* device, bool hdr, HANDLE arrived)
	{
		Stop();
		if (!capture::GraphicsCaptureSession::IsSupported())
			winrt::throw_hresult(HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED));
		const auto make = winrt::get_activation_factory<capture::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
		winrt::check_hresult(make->CreateForWindow(window, winrt::guid_of<capture::GraphicsCaptureItem>(), winrt::put_abi(item)));
		ComPtr<IDXGIDevice> dxgi;
		winrt::check_hresult(device->QueryInterface(IID_PPV_ARGS(&dxgi)));
		winrt::com_ptr<::IInspectable> wrapped;
		winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dxgi.Get(), wrapped.put()));
		on = wrapped.as<directx::Direct3D11::IDirect3DDevice>();
		format = hdr ? directx::DirectXPixelFormat::R16G16B16A16Float : directx::DirectXPixelFormat::B8G8R8A8UIntNormalized;
		size = item.Size();
		gone.store(false, std::memory_order_relaxed);
		closed = item.Closed(winrt::auto_revoke, [this, arrived](auto&&, auto&&) {
			gone.store(true, std::memory_order_release);
			SetEvent(arrived);
		});
		pool = capture::Direct3D11CaptureFramePool::CreateFreeThreaded(on, format, 2, size);
		came = pool.FrameArrived(winrt::auto_revoke, [arrived](auto&&, auto&&) { SetEvent(arrived); });
		session = pool.CreateCaptureSession(item);
		constexpr const wchar_t* kSession = L"Windows.Graphics.Capture.GraphicsCaptureSession";
		if (Has(kSession, L"IsCursorCaptureEnabled"))
			session.IsCursorCaptureEnabled(false); // Windows draws it over everything, the frames as well
		// Windows 10 draws a yellow edge around the window. 11 leaves it out for a program that asks
		if (Has(kSession, L"IsBorderRequired"))
			try
			{
				capture::GraphicsCaptureAccess::RequestAccessAsync(capture::GraphicsCaptureAccessKind::Borderless).get();
				session.IsBorderRequired(false);
			}
			catch (const winrt::hresult_error& e)
			{
				FrontLog("the edge around the window stays: 0x%08x", static_cast<unsigned>(e.code().value));
			}
		// Newer ones give 60 pictures a second unless they're asked for more
		[](auto& s) {
			if constexpr (requires { s.MinUpdateInterval(winrt::Windows::Foundation::TimeSpan{}); })
				if (Has(kSession, L"MinUpdateInterval"))
					s.MinUpdateInterval(std::chrono::milliseconds(1));
		}(session);
		session.StartCapture();
	}

	void Stop() noexcept
	{
		try
		{
			came.revoke();
			closed.revoke();
			if (frame)
				frame.Close();
			if (session)
				session.Close();
			if (pool)
				pool.Close();
		}
		catch (...) // its window or its device is gone
		{
		}
		frame = nullptr;
		session = nullptr;
		pool = nullptr;
		item = nullptr;
		on = nullptr;
	}

	bool Gone() const noexcept { return gone.load(std::memory_order_acquire); }

	// The newest one there is, until the next call. at: when it was composed, in QueryPerformanceCounter ticks
	bool Newest(ComPtr<ID3D11Texture2D>& texture, int64_t& at)
	{
		bool one = false;
		while (pool)
		{
			const auto next = pool.TryGetNextFrame();
			if (!next)
				break;
			if (frame)
				frame.Close();
			frame = next;
			one = true;
		}
		if (!one)
			return false;
		const auto now = frame.ContentSize();
		if (now.Width != size.Width || now.Height != size.Height)
		{
			// The window has another size: this picture is still in a texture of the last one's
			frame.Close();
			frame = nullptr;
			size = now;
			if (size.Width > 0 && size.Height > 0)
				pool.Recreate(on, format, 2, size);
			return false;
		}
		const auto access = frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>();
		winrt::check_hresult(access->GetInterface(IID_PPV_ARGS(texture.ReleaseAndGetAddressOf())));
		LARGE_INTEGER ticks{};
		QueryPerformanceFrequency(&ticks);
		at = static_cast<int64_t>(static_cast<double>(frame.SystemRelativeTime().count()) * static_cast<double>(ticks.QuadPart) / 1e7);
		return true;
	}
	int32_t Width() const noexcept { return size.Width; }
	int32_t Height() const noexcept { return size.Height; }

private:
	capture::GraphicsCaptureItem item{ nullptr };
	directx::Direct3D11::IDirect3DDevice on{ nullptr };
	capture::Direct3D11CaptureFramePool pool{ nullptr };
	capture::GraphicsCaptureSession session{ nullptr };
	capture::Direct3D11CaptureFrame frame{ nullptr };
	capture::GraphicsCaptureItem::Closed_revoker closed;
	capture::Direct3D11CaptureFramePool::FrameArrived_revoker came;
	directx::DirectXPixelFormat format{};
	winrt::Windows::Graphics::SizeInt32 size{};
	std::atomic<bool> gone{ false };
};

bool IsHdr(HWND window) noexcept
{
	const HMONITOR monitor = MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
	ComPtr<IDXGIFactory1> factory;
	ComPtr<IDXGIAdapter1> adapter;
	if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
		return false;
	for (UINT a = 0u; factory->EnumAdapters1(a, adapter.ReleaseAndGetAddressOf()) == S_OK; ++a)
	{
		ComPtr<IDXGIOutput> output;
		for (UINT o = 0u; adapter->EnumOutputs(o, output.ReleaseAndGetAddressOf()) == S_OK; ++o)
		{
			ComPtr<IDXGIOutput6> six;
			DXGI_OUTPUT_DESC1 d{};
			if (SUCCEEDED(output.As(&six)) && SUCCEEDED(six->GetDesc1(&d)) && d.Monitor == monitor)
				return d.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
		}
	}
	return false;
}

// Windows shares the graphics card out by the programs' priority. A game that fills the card is before this program with its frames, and they come
// late. The high class goes before the game's normal one, but not before the desktop's. Only an administrator's program can have it: it is asked for
// once and nothing else changes when it isn't given
void AskForTheCard() noexcept
{
	HANDLE token = nullptr;
	if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token))
	{
		TOKEN_PRIVILEGES p{};
		p.PrivilegeCount = 1u;
		p.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
		if (LookupPrivilegeValueW(nullptr, L"SeIncreaseBasePriorityPrivilege", &p.Privileges[0].Luid))
			AdjustTokenPrivileges(token, FALSE, &p, 0u, nullptr, nullptr);
		CloseHandle(token);
	}
	constexpr int kHigh = 4; // D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH, of d3dkmthk.h
	const HMODULE gdi = GetModuleHandleW(L"gdi32.dll");
	const auto set = gdi ? reinterpret_cast<LONG(WINAPI*)(HANDLE, int)>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTSetProcessSchedulingPriorityClass"))) : nullptr;
	const auto get = gdi ? reinterpret_cast<LONG(WINAPI*)(HANDLE, int*)>(reinterpret_cast<void*>(GetProcAddress(gdi, "D3DKMTGetProcessSchedulingPriorityClass"))) : nullptr;
	const LONG status = set ? set(GetCurrentProcess(), kHigh) : static_cast<LONG>(0xC0000139L); // STATUS_ENTRYPOINT_NOT_FOUND
	int has = -1;
	if (get)
		(void)get(GetCurrentProcess(), &has);
	if (status == 0 && has == kHigh)
		FrontLog("the graphics card's priority: high");
	else
		FrontLog("the graphics card's priority: as it was (0x%08lx, class %d). XeMFG-Host.exe has to be started as an administrator", static_cast<unsigned long>(status), has);
}

class Outside
{
public:
	int Run(HWND first) noexcept
	{
		// A second one would take the key from this one
		const HANDLE only = first ? nullptr : CreateMutexW(nullptr, FALSE, L"Local\\XeMFG from outside the game");
		if (only && GetLastError() == ERROR_ALREADY_EXISTS)
		{
			MessageBoxW(nullptr, L"XeMFG is running already: its icon is beside the clock.", L"XeMFG", MB_OK | MB_ICONINFORMATION);
			return 0;
		}
		SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
		SetPriorityClass(GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS);
		winrt::init_apartment();
		Front& front = Front::Get();
		if (!front.Start(nullptr, true) || !MakeWindow())
			return 1;
		const std::wstring ini = front.Folder() + L"XeMFG-Standalone.ini";
		if (GetPrivateProfileIntW(L"Standalone", L"OutsideGpuPriority", 0, ini.c_str()) != 0)
			AskForTheCard();
		start = ReadHotKey(GetPrivateProfileIntW(L"Standalone", L"OutsideKey", 1607, ini.c_str()));
		menuKey = GetPrivateProfileIntW(L"Standalone", L"MenuKey", 45, ini.c_str());
		const std::wstring key = KeyName();
		const UINT with = (start.shift ? MOD_SHIFT : 0u) | (start.control ? MOD_CONTROL : 0u) | (start.alt ? MOD_ALT : 0u) | MOD_NOREPEAT;
		const bool keyed = start.key != 0u && RegisterHotKey(window, kStartKey, with, start.key);
		if (!first)
		{
			Tray(true);
			if (keyed)
				Tell((L"With the game in front, " + key + L" turns the frames on and off.").c_str());
			else
				Tell((key + L" belongs to another program. OutsideKey in XeMFG-Standalone.ini is another one.").c_str());
		}
		FrontLog("%ls turns it on and off%s", key.c_str(), keyed ? "" : ", but belongs to another program");
		if (first && !Attach(first))
			return 1;

		for (bool quit = false; !quit;)
		{
			const DWORD woke = MsgWaitForMultipleObjectsEx(1u, &arrived, game ? 50u : INFINITE, QS_ALLINPUT, MWMO_INPUTAVAILABLE);
			MSG m{};
			while (PeekMessageW(&m, nullptr, 0u, 0u, PM_REMOVE))
			{
				quit = quit || m.message == WM_QUIT;
				TranslateMessage(&m);
				DispatchMessageW(&m);
			}
			if (!game)
				continue;
			if (pictures.Gone() || !IsWindow(game))
			{
				FrontLog("the game's window is gone");
				Detach();
				quit = quit || first;
				continue;
			}
			Place();
			FollowMenu();
			if (woke == WAIT_OBJECT_0)
				Take();
			Watch();
		}
		Detach();
		Tray(false);
		front.End(3000u);
		return 0;
	}

private:
	bool MakeWindow() noexcept
	{
		arrived = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		WNDCLASSEXW c{ sizeof(c) };
		c.lpfnWndProc = &Procedure;
		c.hInstance = GetModuleHandleW(nullptr);
		c.hCursor = LoadCursorW(nullptr, IDC_ARROW);
		c.lpszClassName = L"XeMFG frames";
		RegisterClassExW(&c);
		// Layered, or the mouse only goes through to windows of this thread. No surface of its own: it is all the host's
		window = CreateWindowExW(kThrough | WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOREDIRECTIONBITMAP, c.lpszClassName, L"XeMFG", WS_POPUP,
			0, 0, 1, 1, nullptr, nullptr, c.hInstance, this);
		if (window)
			SetLayeredWindowAttributes(window, 0u, 255u, LWA_ALPHA);
		else
			FrontLog("the window for the frames couldn't be made (%lu)", GetLastError());
		return window && arrived;
	}

	bool Attach(HWND asked) noexcept
	{
		Detach();
		const HWND root = asked ? GetAncestor(asked, GA_ROOT) : nullptr;
		wchar_t name[64]{};
		DWORD process = 0u;
		if (root)
		{
			GetWindowThreadProcessId(root, &process);
			GetClassNameW(root, name, static_cast<int>(std::size(name)));
		}
		if (!root || process == GetCurrentProcessId() || root == GetShellWindow() || std::wcscmp(name, L"WorkerW") == 0 || std::wcscmp(name, L"Shell_TrayWnd") == 0)
		{
			Tell(L"There is no game's window in front.");
			return false;
		}
		wchar_t title[128]{};
		GetWindowTextW(root, title, static_cast<int>(std::size(title)));
		hdr = IsHdr(root);
		if (!Capture(root))
			return false;
		game = root;
		games = process;
		since = GetTickCount64();
		lastPicture = 0u;
		wanted = {};
		FrontLog("the window \"%ls\" of process %lu%s", title, process, hdr ? ", HDR" : "");
		Place();
		return true;
	}

	bool Capture(HWND root) noexcept
	{
		if (!bridge.Start(nullptr))
		{
			Tell(L"Direct3D 11 doesn't start. XeMFG-Outside.log says more.");
			return false;
		}
		try
		{
			pictures.Start(root, bridge.Device(), hdr, arrived);
			return true;
		}
		catch (const winrt::hresult_error& e)
		{
			FrontLog("Windows doesn't give the window's picture: 0x%08x %ls", static_cast<unsigned>(e.code().value), e.message().c_str());
		}
		catch (...)
		{
			FrontLog("Windows doesn't give the window's picture");
		}
		pictures.Stop();
		Tell(L"Windows doesn't give the picture of this window. It takes Windows 10 1903 or newer.");
		return false;
	}

	void Detach() noexcept
	{
		if (!game)
			return;
		if (gBlock && gBlock->menuOpen.load(std::memory_order_acquire) != 0u)
			gBlock->menuAsked.fetch_add(1u, std::memory_order_acq_rel);
		if (menu)
			ShowMenu(false);
		pictures.Stop();
		Front::Get().Leave();
		bridge.Close();
		game = nullptr;
		Seen(false);
	}

	// Over the game's part of its window, as long as the game or the menu has the keyboard
	void Place() noexcept
	{
		const HWND front = GetForegroundWindow();
		RECT inside{}, all{};
		POINT corner{};
		const bool there = IsWindowVisible(game) && !IsIconic(game) && GetClientRect(game, &inside) && ClientToScreen(game, &corner) && inside.right > 0 && inside.bottom > 0 &&
			(front == nullptr || front == window || GetAncestor(front, GA_ROOT) == game);
		if (there)
		{
			client = { corner.x, corner.y, corner.x + inside.right, corner.y + inside.bottom };
			if (FAILED(DwmGetWindowAttribute(game, DWMWA_EXTENDED_FRAME_BOUNDS, &all, sizeof(all))))
				GetWindowRect(game, &all);
			frame = { all.left, all.top, all.right, all.bottom };
		}
		if (there && (!seen || !(client == placed)))
		{
			SetWindowPos(window, HWND_TOPMOST, client.left, client.top, client.Width(), client.Height(), SWP_NOACTIVATE | SWP_SHOWWINDOW);
			placed = client;
		}
		Seen(there);
	}

	void Seen(bool on) noexcept
	{
		if (on == seen)
			return;
		seen = on;
		if (!on)
		{
			Front::Get().Hide(); // or an old picture is there first when it comes back
			ShowWindow(window, SW_HIDE);
			UnregisterHotKey(window, kMenuKey);
		}
		else if (menuKey != 0u && !RegisterHotKey(window, kMenuKey, MOD_NOREPEAT, menuKey))
			FrontLog("the menu's key belongs to another program (%lu)", GetLastError());
	}

	void Take() noexcept
	{
		ComPtr<ID3D11Texture2D> texture;
		int64_t at = 0;
		try
		{
			if (!pictures.Newest(texture, at))
				return;
		}
		catch (const winrt::hresult_error& e)
		{
			FrontLog("the window's next picture: 0x%08x", static_cast<unsigned>(e.code().value));
			const HWND again = game;
			Detach();
			Attach(again); // the device is gone, or there is another display
			return;
		}
		lastPicture = GetTickCount64();
		if (!seen)
			return;
		const Box part = GamesPart(pictures.Width(), pictures.Height(), frame, client);
		if (part.Width() <= 0)
			return;
		// A size that somebody is still pulling at isn't worth the host's while: it makes everything again for it
		if (part.Width() != wanted.Width() || part.Height() != wanted.Height())
		{
			if (wanted.Width() > 0)
				Front::Get().Hide();
			wanted = part;
			steadyAt = lastPicture + (steadyAt != 0u ? 250u : 0u);
		}
		if (lastPicture < steadyAt)
			return;

		Picture p{};
		p.api = Api::D3D11;
		p.window = window;
		p.width = static_cast<uint32_t>(part.Width());
		p.height = static_cast<uint32_t>(part.Height());
		p.format = static_cast<uint32_t>(hdr ? DXGI_FORMAT_R16G16B16A16_FLOAT : DXGI_FORMAT_B8G8R8A8_UNORM);
		p.colorSpace = static_cast<uint32_t>(hdr ? DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 : DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709);
		p.flags = kRequestOutside;
		p.adapter = bridge.Adapter();
		p.process = games;
		p.at = at;
		Front& front = Front::Get();
		switch (front.Next(p, bridge.Taken(), [](uint64_t, uint32_t) {}))
		{
		case Step::Open:
			front.Opened(bridge.Open(front.Handles()));
			break;
		case Step::Copy:
		{
			const D3D11_BOX box{ static_cast<UINT>(part.left), static_cast<UINT>(part.top), 0u, static_cast<UINT>(part.right), static_cast<UINT>(part.bottom), 1u };
			if (bridge.Copy(texture.Get(), front.Slot(), front.Number(), &box))
				front.Handed();
			break;
		}
		case Step::Nothing:
			break;
		}
		Front::CallIsOver();
	}

	// What only the person can do something about
	void Watch() noexcept
	{
		if (Front::Get().Broken() || (gBlock && gBlock->state.load(std::memory_order_acquire) == static_cast<uint32_t>(HostState::Failed)))
		{
			const std::string why = gBlock ? ReasonName(static_cast<Reason>(gBlock->reason.load())) : "";
			Tell((L"The frames can't be made: " + std::wstring(why.begin(), why.end()) + L". XeMFG-Outside.log says more. Then quit it here and start it again.").c_str());
			Detach();
			return;
		}
		if (saidExclusive || GetTickCount64() < (std::max)(since, lastPicture) + 2000u)
			return;
		QUERY_USER_NOTIFICATION_STATE now{};
		if (SUCCEEDED(SHQueryUserNotificationState(&now)) && now == QUNS_RUNNING_D3D_FULL_SCREEN)
		{
			saidExclusive = true;
			Tell(L"The game has the display for itself (exclusive fullscreen), so there is no picture. Borderless or windowed works.");
		}
	}

	// ---- The menu: the host draws it, and gets the mouse and the keyboard from this window ---------------------------------------------

	void ShowMenu(bool open) noexcept
	{
		menu = open;
		menuAt = GetTickCount64();
		const LONG_PTR style = GetWindowLongPtrW(window, GWL_EXSTYLE);
		SetWindowLongPtrW(window, GWL_EXSTYLE, open ? style & ~kThrough : style | kThrough);
		SetForegroundWindow(open ? window : game); // the game lets go of the mouse, too
	}

	void FollowMenu() noexcept
	{
		const bool open = gBlock && gBlock->menuOpen.load(std::memory_order_acquire) != 0u;
		if (open != menu && GetTickCount64() > menuAt + 1000u) // the host takes a moment
			ShowMenu(open);
	}

	void Pressed(int which) noexcept
	{
		if (which == kStartKey)
		{
			if (game)
			{
				FrontLog("turned off for this window");
				Detach();
			}
			else
				Attach(GetForegroundWindow());
			return;
		}
		if (which != kMenuKey || !game || !gBlock)
			return;
		gBlock->menuAsked.fetch_add(1u, std::memory_order_acq_rel);
		ShowMenu(!menu);
	}

	static void Push(UINT m, WPARAM w, LPARAM l) noexcept
	{
		const uint32_t n = gBlock->inputs.load(std::memory_order_relaxed);
		gBlock->input[n % kInputs] = { m, static_cast<uint32_t>(w), static_cast<int32_t>(l) };
		gBlock->inputs.store(n + 1u, std::memory_order_release);
	}

	// ---- The icon beside the clock --------------------------------------------------------------------------------------------------

	std::wstring KeyName() const
	{
		wchar_t name[64]{};
		GetKeyNameTextW(static_cast<LONG>(MapVirtualKeyW(start.key, MAPVK_VK_TO_VSC) << 16), name, static_cast<int>(std::size(name)));
		return std::wstring(start.control ? L"Ctrl+" : L"") + (start.alt ? L"Alt+" : L"") + (start.shift ? L"Shift+" : L"") + name;
	}

	NOTIFYICONDATAW Icon(UINT flags) const noexcept
	{
		NOTIFYICONDATAW d{};
		d.cbSize = sizeof(d);
		d.hWnd = window;
		d.uID = 1u;
		d.uFlags = flags;
		return d;
	}

	void Tray(bool on) noexcept
	{
		NOTIFYICONDATAW d = Icon(NIF_ICON | NIF_MESSAGE | NIF_TIP);
		d.uCallbackMessage = kTray;
		d.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
		wcscpy_s(d.szTip, L"XeMFG");
		tray = Shell_NotifyIconW(on ? NIM_ADD : NIM_DELETE, &d) && on;
	}

	void Tell(const wchar_t* text) noexcept
	{
		FrontLog("%ls", text);
		if (!tray)
			return;
		NOTIFYICONDATAW d = Icon(NIF_INFO);
		wcscpy_s(d.szInfoTitle, L"XeMFG");
		wcsncpy_s(d.szInfo, text, _TRUNCATE);
		Shell_NotifyIconW(NIM_MODIFY, &d);
	}

	void TrayMenu() noexcept
	{
		const HMENU list = CreatePopupMenu();
		if (!list)
			return;
		AppendMenuW(list, MF_STRING | MF_GRAYED, 0u, (KeyName() + L" in the game: on and off").c_str());
		AppendMenuW(list, MF_STRING, kQuit, L"Quit");
		POINT at{};
		GetCursorPos(&at);
		SetForegroundWindow(window); // or it doesn't close by itself
		if (TrackPopupMenu(list, TPM_RETURNCMD | TPM_NONOTIFY, at.x, at.y, 0, window, nullptr) == static_cast<BOOL>(kQuit))
			PostQuitMessage(0);
		DestroyMenu(list);
	}

	static LRESULT CALLBACK Procedure(HWND w, UINT m, WPARAM wp, LPARAM lp) noexcept
	{
		if (m == WM_NCCREATE)
			SetWindowLongPtrW(w, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<const CREATESTRUCTW*>(lp)->lpCreateParams));
		auto* const self = reinterpret_cast<Outside*>(GetWindowLongPtrW(w, GWLP_USERDATA));
		if (!self)
			return DefWindowProcW(w, m, wp, lp);
		switch (m)
		{
		case WM_HOTKEY:
			self->Pressed(static_cast<int>(wp));
			return 0;
		case kTray:
			if (LOWORD(lp) == WM_RBUTTONUP || LOWORD(lp) == WM_LBUTTONUP)
				self->TrayMenu();
			return 0;
		case WM_CLOSE: // Alt+F4 while the menu is open
			self->Detach();
			return 0;
		case WM_MOUSEMOVE:
		case WM_LBUTTONDOWN:
		case WM_LBUTTONDBLCLK:
		case WM_LBUTTONUP:
		case WM_RBUTTONDOWN:
		case WM_RBUTTONDBLCLK:
		case WM_RBUTTONUP:
		case WM_MBUTTONDOWN:
		case WM_MOUSEWHEEL:
		case WM_KEYDOWN:
		case WM_KEYUP:
		case WM_CHAR:
			if (self->menu && gBlock)
				Push(m, wp, lp);
			return 0;
		default:
			return DefWindowProcW(w, m, wp, lp);
		}
	}

	HWND window = nullptr, game = nullptr;
	HANDLE arrived = nullptr;
	DWORD games = 0u; // the game's process
	HotKey start{};
	UINT menuKey = 0u;
	WindowPictures pictures;
	Bridge11 bridge;
	Box client, frame, placed, wanted; // the first three on the screen, the last in the window's picture
	bool hdr = false, seen = false, menu = false, tray = false, saidExclusive = false;
	ULONGLONG since = 0u, lastPicture = 0u, steadyAt = 0u, menuAt = 0u;
};
} // namespace

// Front.cpp calls it with every picture. In a game this is Input.cpp's
void WatchInput(HWND, Block* block) noexcept { gBlock = block; }

int RunOutside(HWND window) noexcept
{
	static Outside& outside = *new Outside; // Windows may still call when the process ends
	return outside.Run(window);
}

} // namespace xemfg_standalone
