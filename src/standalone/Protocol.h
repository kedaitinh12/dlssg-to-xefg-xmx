#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone: frame generation without OptiScaler, for games that have no frame generation of their own.
//
// The front is a small dll in the game (32 or 64-bit). It takes the finished picture where the game shows it, whatever the API, and
// hands it over in a shared texture. The host is 64-bit: it makes the frames between two pictures with this mod's XeFG and shows all of
// them on a surface that the front puts over the game's window. It lives in the game's own process, or in XeMFG-Host.exe for a 32-bit game.
//
// From outside (outside/Outside.h) there is nothing in the game at all: XeMFG-Host.exe, started by itself, is the front and has the host too.
//
// This block is what the two share. Fixed sizes only, no pointers: both builds have to see the same layout. Handles are values that
// are valid in the process that reads them.

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace xemfg_standalone
{

inline constexpr uint32_t kMagic = 0x464D4558u; // "XEMF"
inline constexpr uint32_t kVersion = 10u;
inline constexpr uint32_t kSlots = 3u; // pictures on their way to the host

enum class Api : uint32_t
{
	None = 0,
	D3D11 = 1,
	D3D12 = 2,
	D3D9 = 3,
	OpenGL = 4,
	Vulkan = 5,
	D3D10 = 6,
	D3D8 = 7,
};

enum class HostState : uint32_t
{
	Starting = 0, // nothing to show yet: the game shows its own frames
	Showing = 1,  // the host's surface has the picture
	Passing = 2,  // turned off: the game shows its own frames and hands nothing over
	Failed = 3,   // for good, see hostReason
};

inline constexpr uint32_t kRequestBottomUp = 1u; // the first row is the lowest one (OpenGL)
inline constexpr uint32_t kRequestOutside = 2u;  // the front isn't in the game: Request::window is one of its own, there while the game has the keyboard
inline constexpr uint32_t kRequestWithout = 4u;  // the front has the pictures as they were before the game drew its interface, too (Block::slotWithout)

// Block::gameWaits
inline constexpr uint32_t kWaitsNot = 0u;     // the game doesn't wait for its own pictures, or nobody has seen it
inline constexpr uint32_t kWaitsItsOwn = 1u;  // it can, and has the number on their way that it asked for
inline constexpr uint32_t kWaitsOneMore = 2u; // it has one more

inline constexpr uint32_t kInputs = 64u;

// A window message for the menu, which the game doesn't get while the menu is open
struct Input
{
	uint32_t message;
	uint32_t wParam;
	int32_t lParam; // the mouse: x in the lower 16 bits, y in the upper, in pixels of the window
};

// What the front has. It writes everything else, then the generation
struct Request
{
	std::atomic<uint32_t> generation;
	uint32_t width, height;
	uint32_t format;     // DXGI_FORMAT of the picture and of the slots
	uint32_t colorSpace; // DXGI_COLOR_SPACE_TYPE
	uint32_t flags;
	uint32_t luidLow;
	int32_t luidHigh;
	uint64_t window; // HWND
};

// What the host made for a request. The same rule
struct Reply
{
	std::atomic<uint32_t> generation;
	uint32_t ok;
	uint64_t slot[kSlots];      // NT handles of D3D12 textures, for the front's process
	uint64_t slotBytes[kSlots]; // the size of their memory, which OpenGL and Vulkan ask for
	uint64_t readyFence;        // the front signals n behind the copy of picture n
	uint64_t takenFence;        // the host signals n when picture n's slot is free again
	uint64_t surface;           // a DirectComposition surface; 0: the host has no picture of its own to show
};

// What the game drew a picture with, for the generator: the front finds it in 64-bit Direct3D 11 and 12 games (front/Scene.h), where the host
// is in the same process
inline constexpr uint32_t kSceneDepth = 1u;    // there is depth for this picture
inline constexpr uint32_t kSceneMotion = 2u;   // and the game's own motion vectors, to the picture handed over before this one
inline constexpr uint32_t kSceneReversed = 4u; // 1 is near
inline constexpr uint32_t kSceneCamera = 8u;   // clipToPrevClip is set
inline constexpr uint32_t kSceneHudless = 16u; // there is a picture without the game's interface, too
inline constexpr uint32_t kSceneHudlessBottomUp = 32u;

struct SceneFrame
{
	uint32_t flags;
	uint32_t generation;       // of the textures
	float motionScale[2];      // to pixels of the motion texture
	float nearPlane, farPlane; // of the depth
	float verticalFov;         // radians
	float clipToPrevClip[16];  // row major, for row vectors: x to the right, y up, z as in the depth texture
	uint32_t unused;
};

// Front to host. The generation is written last
struct SceneTextures
{
	std::atomic<uint32_t> generation;
	std::atomic<uint32_t> opened; // by the host: the front closes the handles and may make others
	uint32_t width, height;
	uint64_t depth[kSlots], motion[kSlots]; // NT handles of D3D12 textures, R32_FLOAT and R16G16_FLOAT
	uint64_t fence;                         // the front signals n behind the copies for picture n
	uint64_t hudless[kSlots];               // the same, of the picture's size. 0: the game doesn't have it
	uint32_t hudlessFormat, unused;         // DXGI_FORMAT
};

struct Block
{
	uint32_t magic, version, bytes;
	Api api;
	uint32_t gamePid, hostPid;

	Request request;
	Reply reply;

	// Front to host
	alignas(8) std::atomic<uint64_t> picture; // the last one handed over, 1 for the first; its slot is picture % kSlots
	std::atomic<int64_t> pictureTime[kSlots]; // QueryPerformanceCounter where the game showed it
	std::atomic<uint32_t> pictureGeneration[kSlots];
	std::atomic<uint32_t> stop;
	std::atomic<uint32_t> clientWidth, clientHeight; // of the game's window, 0 while it is minimized
	std::atomic<uint32_t> inputs;                    // how many there were so far
	Input input[kInputs];                            // the last ones, n is in n % kInputs

	// Host to front
	std::atomic<uint32_t> state; // HostState
	std::atomic<uint32_t> reason;
	std::atomic<uint32_t> menuOpen; // the front keeps the mouse and the keyboard from the game
	std::atomic<uint32_t> multiplier; // frames shown per picture of the game
	std::atomic<uint32_t> surfaceWidth, surfaceHeight;
	alignas(8) std::atomic<int64_t> minimumInterval; // the game's shortest frame, in QueryPerformanceCounter ticks: what the display can show
	std::atomic<uint64_t> beat;                      // goes up with every frame the host shows

	// For the log and the menu
	std::atomic<uint64_t> shown, generated, late, skipped;
	std::atomic<float> gameMs, shownMs, gpuMs, unevenPercent;

	// Front to host
	std::atomic<int64_t> held; // how long the last picture was held back for minimumInterval and `even`, at its start and its end, in ticks
	SceneTextures sceneTextures;
	SceneFrame scene[kSlots]; // of the picture in the slot, written before it is handed over
	char sceneText[160];      // for the menu: what was found, or why nothing was

	// Host to front
	std::atomic<uint32_t> oneAhead; // not 0: the game waits until the graphics card is through with its last picture before it goes on from this one
	std::atomic<uint32_t> even; // not 0: a game whose pictures take short and long in turn is held back a little after the short ones (Evener)

	// Front to host, for the measurements: of the picture in the slot, written before it is handed over
	int64_t pictureBegan[kSlots];   // where the game's call before this one came back, 0 when that isn't known
	int64_t pictureCalled[kSlots];  // where it called to show this one
	uint32_t pictureCalls[kSlots];  // how many such calls there were so far
	std::atomic<uint32_t> menuAsked; // how often the menu's key came another way than by the keyboard's state: Windows gives it to the front from outside

	// Host to front
	alignas(8) std::atomic<uint64_t> through; // the last picture that the graphics card is through with
	std::atomic<int64_t> throughAt[kSlots];   // since when, for the picture in the slot. 0: nobody saw

	// kRequestWithout
	uint64_t slotWithout[kSlots];                 // host to front, with the reply: as Reply::slot, for the picture without the game's interface
	std::atomic<uint32_t> pictureWithout[kSlots]; // front to host: 1: there is one for the picture in the slot. Written before that is handed over

	std::atomic<uint32_t> limitAtStart; // host to front. Not 0: minimumInterval is waited for at the start of a picture (LimitStart)
	std::atomic<uint32_t> oneMore;      // host to front. Not 0: a game that waits for its own pictures may have one more on its way while it is held (OneMore)
	std::atomic<uint32_t> gameWaits;    // front to host, for the menu: kWaits...
};

static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<int64_t>::is_always_lock_free && std::atomic<float>::is_always_lock_free);
static_assert(sizeof(std::atomic<uint32_t>) == 4u && sizeof(std::atomic<uint64_t>) == 8u && sizeof(std::atomic<float>) == 4u);
static_assert(sizeof(Request) == 40u && offsetof(Request, window) == 32u);
static_assert(sizeof(Reply) == 80u && offsetof(Reply, slot) == 8u && offsetof(Reply, surface) == 72u);
static_assert(offsetof(Block, request) == 24u && offsetof(Block, reply) == 64u && offsetof(Block, picture) == 144u);
static_assert(offsetof(Block, pictureTime) == 152u && offsetof(Block, pictureGeneration) == 176u && offsetof(Block, stop) == 188u);
static_assert(offsetof(Block, inputs) == 200u && offsetof(Block, input) == 204u && offsetof(Block, state) == 972u);
static_assert(offsetof(Block, minimumInterval) == 1000u && offsetof(Block, beat) == 1008u && offsetof(Block, shown) == 1016u);
static_assert(offsetof(Block, gameMs) == 1048u && offsetof(Block, held) == 1064u);
static_assert(sizeof(SceneFrame) == 96u && sizeof(SceneTextures) == 104u);
static_assert(offsetof(Block, sceneTextures) == 1072u && offsetof(Block, scene) == 1176u && offsetof(Block, sceneText) == 1464u && offsetof(Block, oneAhead) == 1624u);
static_assert(offsetof(Block, pictureBegan) == 1632u && offsetof(Block, pictureCalls) == 1680u && offsetof(Block, through) == 1696u);
static_assert(offsetof(Block, slotWithout) == 1728u && offsetof(Block, pictureWithout) == 1752u && offsetof(Block, limitAtStart) == 1764u && offsetof(Block, gameWaits) == 1772u && sizeof(Block) == 1776u);

// The words for hostReason
enum class Reason : uint32_t
{
	None = 0,
	OtherHost = 1,       // OptiScaler is in the process
	NoAdapter = 2,       // the game's GPU isn't there for D3D12
	NoDevice = 3,        // D3D12 refused
	NoGenerator = 4,     // XeFG didn't start (no libxess_fg.dll, or the log says why)
	NoSurface = 5,       // DirectComposition refused
	NoShared = 6,        // the shared textures couldn't be made or opened
	Format = 7,          // a picture format that isn't taken
	DeviceLost = 8,
	Generation = 9,      // XeFG failed on a frame
	Exclusive = 10,      // exclusive fullscreen: nothing can be put over it
};

inline constexpr const char* ReasonName(Reason r) noexcept
{
	switch (r)
	{
	case Reason::None: return "none";
	case Reason::OtherHost: return "optiscaler_present";
	case Reason::NoAdapter: return "no_adapter";
	case Reason::NoDevice: return "no_d3d12_device";
	case Reason::NoGenerator: return "xefg_not_available";
	case Reason::NoSurface: return "no_directcomposition";
	case Reason::NoShared: return "no_shared_textures";
	case Reason::Format: return "picture_format";
	case Reason::DeviceLost: return "device_lost";
	case Reason::Generation: return "generation_failed";
	case Reason::Exclusive: return "exclusive_fullscreen";
	}
	return "unknown";
}

} // namespace xemfg_standalone
