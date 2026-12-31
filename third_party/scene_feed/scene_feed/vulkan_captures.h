#pragma once
// SceneFeed live, the Vulkan front: what the ring gave out as the capture that the feed works with. XeMFG: this much of MFG-Unlocker 1.8.1's
// vulkan_front.cpp, as vulkan_front_device.cpp.
#include "scene_feed/live_policy.h"
#include "scene_feed/live_types.h"
#include "scene_feed/vulkan_input_ring.h"
#include "scene_feed/vulkan_observer_policy.h"

namespace scene_feed::vulkan_front
{
// The game's upscaler inputs as the capture a DirectX game's own call makes (live.cpp CaptureOfFg, GameCallLocked).
inline live::SceneCapture Scene12(const InputRing::Taken& taken) noexcept
{
    const xess_vulkan::DlssInputs& in = taken.inputs;
    live::SceneCapture scene{};
    scene.depth = taken.depth;
    scene.depthRead = DXGI_FORMAT_R32_FLOAT;
    scene.depthWidth = in.renderWidth;
    scene.depthHeight = in.renderHeight;
    scene.depthFresh = true;
    scene.reversedKnown = in.flagsKnown;
    scene.reversed = in.depthInverted;
    scene.depthKey = live_policy::kGameKey | uint64_t(taken.runtime);
    scene.velocity = taken.motion;
    scene.velocityFormat = taken.motionFormat;
    scene.velocityWidth = in.motionWidth;
    scene.velocityHeight = in.motionHeight;
    scene.velocityFresh = true;
    scene.velocityKey = live_policy::kGameKey | (uint64_t(taken.runtime) << 8);
    scene.gameInput = taken.runtime;
    scene.gameScaleX = in.motionScaleX;
    scene.gameScaleY = in.motionScaleY;
    scene.jitterDeclared = true;
    scene.gameJitterX = in.jitterX;
    scene.gameJitterY = in.jitterY;
    scene.gameReset = in.reset;
    return scene;
}

// XeMFG: the picture before the interface, with either of the two or alone.
inline void WithPicture(live::SceneCapture& scene, const InputRing::Taken& taken) noexcept
{
    scene.beforeUi = taken.before;
    scene.beforeUiState = D3D12_RESOURCE_STATE_COMMON;
    scene.beforeUiAcross = taken.before != nullptr;     // nothing says that the passes are of one kind each, so the pictures have to fit for longer
}

// What the observer found, as the DirectX observers hand theirs over (live_types.h).
inline live::SceneCapture Observed12(const InputRing::Taken& taken) noexcept
{
    live::SceneCapture scene{};
    const InputRing::Found& depth = taken.foundDepth;
    scene.depth = taken.depth;
    scene.depthRead = DXGI_FORMAT_R32_FLOAT;
    scene.depthWidth = depth.width;
    scene.depthHeight = depth.height;
    scene.depthFresh = true;
    scene.reversedKnown = depth.reversedKnown;
    scene.reversed = depth.reversed;
    scene.depthKey = depth.key;
    scene.depthDraws = depth.draws;
    scene.depthTargets = 1;
    scene.jittered = depth.jitter != 0;
    scene.jitterMixed = depth.jitterMixed;
    const live_policy::JitterOffset jitter = vulkan_observer::JitterOf(depth.jitter);
    scene.jitterX = jitter.x;
    scene.jitterY = jitter.y;
    if (taken.motion) {
        const InputRing::Found& motion = taken.foundMotion;
        scene.velocity = taken.motion;
        scene.velocityFormat = taken.motionFormat;
        scene.velocityWidth = motion.width;
        scene.velocityHeight = motion.height;
        scene.velocityFresh = true;
        scene.velocityKey = motion.key;
        scene.velocityDraws = motion.draws;
        scene.velocityCandidates = 1;
    }
    return scene;
}
}
