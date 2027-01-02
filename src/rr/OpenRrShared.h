#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What OpenRr.cpp (Direct3D 12) and OpenRrVk.cpp (Vulkan) share: OpenRR's runtime, and what of NGX's inputs is what of the runtime's

#include "OpenRr.h"
#include "RrCamera.h"
#include "RrSizes.h"

#include "../../third_party/openrr/opennr_rr_api.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace open_rr::shared
{

struct Runtime
{
	OnrRrApi4 api{};
	OnrRrApi5 vulkan{}; // all null: this runtime has nothing for Vulkan games
	decltype(&OnrRrSetFastMode) setMode = nullptr; // an older one has none
	decltype(&OnrRrNotifyVkCommandBufferReset) commandOver = nullptr;
	decltype(&OnrRrNotifyVkDeviceDestroyed) deviceEnds = nullptr;

	const OnrRrApi& First() const noexcept { return api.v3.v2.v1; }
	bool Load(std::string& why); // it stays loaded. From any thread
	std::string Error() const;
};
extern Runtime runtime;

// The runtime makes Vulkan devices of its own, on this thread. The mod's hooks are for the game's
class Alone
{
public:
	Alone() noexcept;
	~Alone();
	Alone(const Alone&) = delete;
	Alone& operator=(const Alone&) = delete;
};

// For all that follows, and for what a game is at
std::mutex& Mutex() noexcept;
Status& Now() noexcept;
const std::wstring& Network() noexcept; // the nvngx_dlssd.dll that the runtime takes
bool Told(const void* card, std::string* whyNot = nullptr); // whether it can be used on the card with this LUID. The log and the menu hear why not

// What the graphics card may still be at: ended some seconds later. of: the Vulkan device, which can go before that
void LetGo(std::shared_ptr<void> what, const void* of = nullptr);
void EndAllOf(const void* device); // without the mutex

// A texture that the game gives
struct Seen
{
	void* resource = nullptr; // as the runtime has it. Null: there is none that can be read
	uint32_t width = 0u, height = 0u, state = 0u;
	bool whole = false; // whole numbers, which aren't a share of anything
	bool depth = false; // the hardware's, whatever the game says
	bool depthUnlessSaid = false; // where the game says nothing
};
struct Textures
{
	virtual Seen Look(const char* name, bool output) = 0;

protected:
	~Textures() = default;
};

// One of the game's ray reconstructions, on either of the two
struct Pictures
{
	void* context = nullptr;
	rr::Size said, out; // what the game draws by its own word when it made this, and the output
	rr::Size most;      // that it has drawn. The runtime makes room for more by itself, from 0.2.3 on at least
	uint32_t flags = 0u;
	int hardwareDepth = -1, packedRoughness = -1; // -1: the game hasn't said
	int mode = -1;
	uint64_t pictures = 0u, last = 0u; // and when the last one was
	bool told = false; // the log what the game gives
	rr::CameraNews cameraNews;
	bool failed = false;

	// What the game said when it made this. False: it can't be
	bool Begin(const NGXParameter& p, bool& turned);
	// The runtime's for it, of Direct3D 12's device or of Vulkan's
	bool Make(void* d3d12, const OnrRrVkDevice* vulkan, bool turned);
	// The next picture. False: it can't be taken, and has been told
	bool Take(const NGXParameter& p, Textures& textures, OnrRrFrame& f);
	// What the runtime made of it
	NGXResult Took(int32_t result, const OnrRrFrame& f);
	NGXResult Not(std::string why);

private:
	void Look();
};

} // namespace open_rr::shared
