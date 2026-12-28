#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Keeps a game from working ahead of the graphics card, behind OptiScaler's XeFG output. What the player did waits in the graphics card's queue with
// the picture otherwise. The game's thread is held where its call to show a picture comes back: until the graphics card is through with the picture
// before, and then for as long as Holder says (src/standalone/PacerPolicy.h), as the standalone does with LowLatency.
//
// That call is the Present of Intel's swap chain, whose table of methods is changed once the setting is on. When the graphics card is through with a
// picture is seen by a fence behind it on the game's own queue. Nothing waits on the graphics card for this, and no wait here is longer than 100 ms.
// A game with Reflex, XeLL or Anti-Lag 2 sleeps by itself before it reads its input. There is nothing left to hold it for then, so this rests while
// one of them is on. Reflex and XeLL are asked, twice a second. Anti-Lag 2 can't be: what the game tells its driver is listened to, or, where the game
// had said it before, whether its calls take time. The interfaces are those of NVAPI (MIT), of Intel's xell.h and of AMD's Anti-Lag 2 SDK (MIT).

#include <d3d12.h>
#include <dxgi1_4.h>

namespace xemfg_hold
{

using LogLine = void (*)(const char* line) noexcept;
// A function that a loaded dll exports. The test has drivers of its own
using FindFn = void* (*)(const wchar_t* module, const char* name) noexcept;

// key: XeFG's handle. shown: the swap chain that the application shows its pictures with. of: the module that its methods have to be in, null: any
void Attach(const void* key, IDXGISwapChain* shown, ID3D12CommandQueue* queue, HMODULE of, LogLine log, FindFn find = nullptr) noexcept;
void Detach(const void* key) noexcept;
// The XeLL context that this XeFG was given, before or after Attach. XeFG uses it at each picture itself, so it's there for as long as those come
void Latency(const void* key, void* xell) noexcept;
// Once a picture, on any thread: takes hold after the setting was turned on in the game
void Want(bool on) noexcept;

// Below 0: it isn't on, or no picture was shown yet. How long the game was held for the last picture, in ms
double HeldMs() noexcept;
// Null: all is well, or it is off. Else why it does nothing, for "off, ..."
const char* Why() noexcept;

} // namespace xemfg_hold
