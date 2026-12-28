// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/host/HostHold.cpp by itself: a game that works ahead of a graphics card, a swap chain that lets it, and how old what the player did is once the
// card is through with it. The card is a thread here that lets the queue go on, so that a picture takes it as long as it should on any machine.
// Included by standalone_test.cpp, after upscale_checks.h.

#include "../../src/host/HostHold.h"

#include <thread>

namespace hold_checks
{
using upscale_checks::Bench;

inline double Ms()
{
	LARGE_INTEGER t{}, f{};
	QueryPerformanceCounter(&t);
	QueryPerformanceFrequency(&f);
	return static_cast<double>(t.QuadPart) * 1000.0 / static_cast<double>(f.QuadPart);
}
inline void Until(double at)
{
	while (at - Ms() > 2.0)
		Sleep(1);
	while (Ms() < at)
		YieldProcessor();
}

// Lets three pictures wait, as DXGI does
class Chain final : public IDXGISwapChain1
{
public:
	Chain(ID3D12Fence* of) : drawn(of) {}
	~Chain() { CloseHandle(event); }
	uint64_t shown = 0u;
	uint32_t calls1 = 0u;

	HRESULT STDMETHODCALLTYPE Present(UINT, UINT flags) override
	{
		if (flags & DXGI_PRESENT_TEST)
			return S_OK;
		if (++shown > 3u && drawn->GetCompletedValue() < shown - 3u && SUCCEEDED(drawn->SetEventOnCompletion(shown - 3u, event)))
			WaitForSingleObject(event, 2000u);
		return S_OK;
	}
	HRESULT STDMETHODCALLTYPE Present1(UINT interval, UINT flags, const DXGI_PRESENT_PARAMETERS*) override { ++calls1; return Present(interval, flags); }

	HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void**) override { return E_NOINTERFACE; }
	ULONG STDMETHODCALLTYPE AddRef() override { return 1u; }
	ULONG STDMETHODCALLTYPE Release() override { return 1u; }
	HRESULT STDMETHODCALLTYPE SetPrivateData(REFGUID, UINT, const void*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(REFGUID, const IUnknown*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetPrivateData(REFGUID, UINT*, void*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetParent(REFIID, void**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetDevice(REFIID, void**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetBuffer(UINT, REFIID, void**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetFullscreenState(BOOL, IDXGIOutput*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetFullscreenState(BOOL*, IDXGIOutput**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetDesc(DXGI_SWAP_CHAIN_DESC*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE ResizeBuffers(UINT, UINT, UINT, DXGI_FORMAT, UINT) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE ResizeTarget(const DXGI_MODE_DESC*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetContainingOutput(IDXGIOutput**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetFrameStatistics(DXGI_FRAME_STATISTICS*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetLastPresentCount(UINT*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetDesc1(DXGI_SWAP_CHAIN_DESC1*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetFullscreenDesc(DXGI_SWAP_CHAIN_FULLSCREEN_DESC*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetHwnd(HWND*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetCoreWindow(REFIID, void**) override { return E_NOTIMPL; }
	BOOL STDMETHODCALLTYPE IsTemporaryMonoSupported() override { return FALSE; }
	HRESULT STDMETHODCALLTYPE GetRestrictToOutput(IDXGIOutput**) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetBackgroundColor(const DXGI_RGBA*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetBackgroundColor(DXGI_RGBA*) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE SetRotation(DXGI_MODE_ROTATION) override { return E_NOTIMPL; }
	HRESULT STDMETHODCALLTYPE GetRotation(DXGI_MODE_ROTATION*) override { return E_NOTIMPL; }

private:
	ID3D12Fence* const drawn;
	HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
};

struct Played
{
	double fps = 0.0, delay = 0.0;
};
// thinks: the game's own time for a picture. draws: the graphics card's
inline Played Play(Bench& bench, IDXGISwapChain1& chain, ID3D12Fence* gate, ID3D12Fence* drawn, uint64_t& number, double thinks, double draws, int pictures)
{
	const uint64_t first = number;
	std::vector<double> read(static_cast<size_t>(pictures), 0.0), through(read);
	std::atomic<uint64_t> sent = first;
	std::thread card([&] {
		double free = 0.0;
		for (int i = 0; i < pictures; ++i)
		{
			while (sent.load(std::memory_order_acquire) < first + static_cast<uint64_t>(i) + 1u)
				YieldProcessor();
			Until(free = (std::max)(free, Ms()) + draws);
			gate->Signal(first + static_cast<uint64_t>(i) + 1u);
			through[static_cast<size_t>(i)] = Ms();
		}
	});
	for (int i = 0; i < pictures; ++i)
	{
		read[static_cast<size_t>(i)] = Ms();
		Until(Ms() + thinks);
		++number;
		bench.queue->Wait(gate, number);
		bench.queue->Signal(drawn, number);
		sent.store(number, std::memory_order_release);
		if (i % 2 != 0) // games call either
		{
			const DXGI_PRESENT_PARAMETERS p{};
			chain.Present1(0u, 0u, &p);
		}
		else
			chain.Present(0u, 0u);
	}
	card.join();
	Played p;
	const size_t from = static_cast<size_t>(pictures) / 3u, last = static_cast<size_t>(pictures) - 1u;
	for (size_t i = from; i <= last; ++i)
		p.delay += (through[i] - read[i]) / static_cast<double>(last - from + 1u);
	p.fps = static_cast<double>(last - from) * 1000.0 / (through[last] - through[from]);
	return p;
}

inline void Run()
{
	Bench bench;
	ComPtr<ID3D12Fence> gate, drawn;
	if (!bench.Open() || FAILED(bench.device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))) || FAILED(bench.device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&drawn))))
	{
		Check("Low latency: the bench opens", false);
		return;
	}
	Chain chain(drawn.Get());
	IDXGISwapChain1* volatile seen = &chain; // called through its table, as a game does
	uint64_t number = 0u;
	const auto play = [&](double thinks, double draws, int pictures) { return Play(bench, *seen, gate.Get(), drawn.Get(), number, thinks, draws, pictures); };
	const auto say = [](const Played& was, const Played& is) {
		char text[120];
		std::snprintf(text, sizeof(text), "%.1f fps with %.1f ms, %.1f with %.1f without", is.fps, is.delay, was.fps, was.delay);
		return std::string(text);
	};
	static int logged;
	xemfg_hold::Attach(&chain, &chain, bench.queue.Get(), nullptr, [](const char*) noexcept { ++logged; });
	const Played ahead = play(4.0, 20.0, 60);
	const bool nothing = xemfg_hold::HeldMs() < 0.0 && !xemfg_hold::Why();
	xemfg_hold::Want(true);
	const Played held = play(4.0, 20.0, 90);
	const double heldMs = xemfg_hold::HeldMs();
	Check("Low latency: a game that works ahead waits less for the graphics card", nothing && !xemfg_hold::Why() && heldMs > 5.0 && held.delay < ahead.delay * 0.6 && held.fps > ahead.fps * 0.93 && logged == 1,
		say(ahead, held) + ", held for " + std::to_string(heldMs) + " ms");
	const Played quick = play(12.0, 4.0, 90);
	xemfg_hold::Want(false);
	const uint32_t calls = chain.calls1;
	const Played own = play(12.0, 4.0, 60);
	Check("Low latency: it does nothing where the game itself is the slow one", quick.fps > own.fps * 0.95 && quick.delay < own.delay + 1.5, say(own, quick));
	Check("Low latency: off, the game's calls go through as they were", xemfg_hold::HeldMs() < 0.0 && chain.calls1 == calls + 30u && chain.shown == number);

	// A graphics card that doesn't go on
	xemfg_hold::Want(true);
	play(1.0, 2.0, 6);
	const double began = Ms();
	for (int i = 0; i < 4; ++i)
	{
		bench.queue->Wait(gate.Get(), ++number);
		bench.queue->Signal(drawn.Get(), number);
		if (i < 3)
			seen->Present(0u, 0u); // the fourth would wait for its own three
		else
			++chain.shown;
	}
	const double took = Ms() - began;
	const bool waited = took < 700.0;
	gate->Signal(number);
	for (int i = 0; i < 3 && !xemfg_hold::Why(); ++i)
	{
		bench.queue->Wait(gate.Get(), ++number);
		bench.queue->Signal(drawn.Get(), number);
		seen->Present(0u, 0u);
	}
	const bool gaveUp = xemfg_hold::Why() != nullptr;
	gate->Signal(number);
	// Against itself without the box: how fast this machine is at the time says nothing
	const Played after = play(4.0, 10.0, 30);
	xemfg_hold::Want(false);
	const Played loose = play(4.0, 10.0, 30);
	Check("Low latency: a graphics card that stands still is waited for a while, and then not any more", waited && gaveUp && after.fps > loose.fps * 0.6,
		std::to_string(took) + " ms, " + (gaveUp ? "gave up, " : "didn't give up, ") + say(loose, after));
	xemfg_hold::Detach(&chain);
	Check("Low latency: nothing is left of it", !xemfg_hold::Why() && xemfg_hold::HeldMs() < 0.0 && seen->Present(0u, DXGI_PRESENT_TEST) == S_OK);
	if (bench.fence && SUCCEEDED(bench.queue->Signal(bench.fence.Get(), ++bench.done)) && SUCCEEDED(bench.fence->SetEventOnCompletion(bench.done, bench.event)))
		WaitForSingleObject(bench.event, 5000u);
}
} // namespace hold_checks
