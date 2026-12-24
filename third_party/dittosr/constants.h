// The passes' constants (shaders/common.hlsli's cbuffer C, in order) and how they're filled: DittoSR's src/constants.h, and of DittoSettings
// (src/dittosr.h) the members it reads. Nothing in it is changed.
#pragma once
#include <math.h>
#include <stdint.h>

struct DittoSettings {
    float alphaRest = 0.1f;
    float conf = 0.05f;
    float gammaRest = 3.0f;
    float width = 0.8f;
    float react = 1.0f;
    float reactiveScale = 1.0f;
    float exposureScale = 1.0f;
    float jitterSignX = 1.0f, jitterSignY = 1.0f;
    float mvSign = 1.0f;
    float motionGamma = 1.5f;
    float motionShare = 0.15f;
    float motionMinMax = 0.0f;
    float sharpness = 0.6f;
    int sharpenMode = 0;
    float frameWeight = 2.0f;
    float changeScale = 1.0f;
    float shareFar = 0.2f;
    float shareNear = 3.0f;
    float encodePower = 0.5f;
    float motionNear = 1.5f;
    float splitClip = 1.0f;
    int history10 = 1;
    float autoReactive = 0.5f;
    float stabStep = 0.34f;
    float antiShimmer = -1.0f;
    bool tempBox = true;
    bool upThinLock = true;
    int linBlend = 4;
    float historySharpen = 1.0f;
    float depthStab = 0.0f, depthStabFrom = 30.0f;
    float fusedSharpen = 1.0f;
    float alphaSlow = 0.15f, rampLo = 0.25f, rampHi = 2.0f;
    bool indicator = false;
    int debugView = 0;
};

struct DittoConstants {
    float rs[2], os[2], rsRcp[2], osRcp[2];
    float jit[2], ratio, width;
    float alphaRest, conf, reset, gammaRest;
    float react, reactiveScale, stabStep, depthInverted;
    float mvScale[2], mvSize[2];
    float jitCancel[2], preExposure, hdr;
    float exposureScale, hasExposure, hasReactive, debugView;
    float indicator, motionGamma, motionShare, motionMinMax;
    float antiShimmer, sharpness, changeScale, shareFar;
    float shareNear, encodePower, motionNear, splitClip;
    float history10, frameWeight, splitX, autoReactive;
    float autoExposure, historySharpen, fusedSharpen;
    float upBits, spare2, depthStab, farNear;  // (upBits: 1 the temporal clip box, 2 the linear blend, 8 Reinhard's, 16 the blend alone)
    float rampLo, rampHi, spare5, spare6, alphaSlow;
    float sharpenMode;
};
// (61 root constants and the table: 62 DWORDs of D3D12's 64 - at 63, 0.6.9's first build, CreateRootSignature failed on
// a user's RTX 3070)
static_assert(sizeof(DittoConstants) == 61 * 4, "the root constants");

// One upscale's constants from the settings and the frame (DittoFrame or DittoFrameVk: the same numeric fields).
// prevJit: the previous frame's jitter, updated (the vectors' jitter cancellation).
template <class Frame>
void ditto_fill_constants(DittoConstants &k, const DittoSettings &s, const Frame &fr, bool reset, bool hasExposure,
                          bool hasReactive, bool history10, float prevJit[2]) {
    uint32_t rw = fr.rw, rh = fr.rh, ow = fr.ow, oh = fr.oh;
    k = DittoConstants();
    k.rs[0] = (float)rw, k.rs[1] = (float)rh, k.os[0] = (float)ow, k.os[1] = (float)oh;
    k.rsRcp[0] = 1.0f / rw, k.rsRcp[1] = 1.0f / rh, k.osRcp[0] = 1.0f / ow, k.osRcp[1] = 1.0f / oh;
    k.jit[0] = fr.jitX * s.jitterSignX, k.jit[1] = fr.jitY * s.jitterSignY;
    k.ratio = (float)ow / (float)rw;
    // (the narrow Gaussian narrower at low ratios: 0.875 x at 1.5x and below, as it is from 2x - there each output pixel
    // has samples close more often, and the narrower estimate is sharper and steadier at once: at 1.5x, 0.8 -> 0.7 gave
    // the swaying grass's sharpness 0.62 -> 0.76, the pans' shimmer 7.1 -> 6.0 and 7.7 -> 5.7, PSNR +0.15 - 0.36 dB)
    float lo = k.ratio <= 1.5f ? 0.0f : k.ratio >= 2.0f ? 1.0f : (k.ratio - 1.5f) / 0.5f;
    k.width = s.width * (0.875f + 0.125f * lo);
    k.alphaRest = s.alphaRest, k.conf = s.conf, k.reset = reset ? 1.0f : 0.0f, k.gammaRest = s.gammaRest;
    k.react = s.react, k.reactiveScale = s.reactiveScale * fr.reactiveMul;
    k.mvScale[0] = s.mvSign * fr.mvToUv[0], k.mvScale[1] = s.mvSign * fr.mvToUv[1];
    k.mvSize[0] = fr.mvRes[0], k.mvSize[1] = fr.mvRes[1];
    if (fr.jitteredMv) k.jitCancel[0] = (prevJit[0] - k.jit[0]) / rw, k.jitCancel[1] = (prevJit[1] - k.jit[1]) / rh;
    prevJit[0] = k.jit[0], prevJit[1] = k.jit[1];
    k.depthInverted = fr.depthInverted ? 1.0f : 0.0f;
    k.preExposure = fr.preExposure > 0.0f ? fr.preExposure : 1.0f;
    k.hdr = fr.hdr ? 1.0f : 0.0f;
    k.exposureScale = s.exposureScale * fr.exposureMul, k.hasExposure = hasExposure ? 1.0f : 0.0f;
    k.hasReactive = hasReactive ? 1.0f : 0.0f;
    k.debugView = (float)s.debugView, k.indicator = s.indicator ? 1.0f : 0.0f;
    k.motionGamma = s.motionGamma, k.motionShare = s.motionShare, k.motionMinMax = s.motionMinMax;
    k.sharpness = s.sharpness, k.changeScale = s.changeScale;
    k.shareFar = s.shareFar, k.shareNear = s.shareNear, k.encodePower = s.encodePower;
    k.motionNear = s.motionNear, k.splitClip = s.splitClip;
    k.history10 = history10 ? 1.0f : 0.0f;
    k.frameWeight = s.frameWeight < 0.25f ? 0.25f : s.frameWeight > 4.0f ? 4.0f : s.frameWeight;
    // (below 1.5x the weight in use - the user's or FSR 3.1's settings' - x 0.5 at 1x, easing back by 1.5x: at 1x every
    // pixel has a sample near it each frame, and at 1.5x's weight each one took too much of it - the panning grass
    // shimmered more than at 1.5x (5.13 against 4.05). Halved: 2.92, its PSNR +0.64 dB, the still grass +0.49 dB, the
    // glints' shimmer 1.54 -> 0.89, the tiles' moving square as it was (-0.05 dB). The menu shows the value as set)
    float r15 = k.ratio <= 1.0f ? 0.0f : k.ratio >= 1.5f ? 1.0f : (k.ratio - 1.0f) / 0.5f;
    k.frameWeight *= 0.5f + 0.5f * r15;
    k.autoReactive = hasReactive ? 0.0f : s.autoReactive;  // (the game's own mask wins)
    k.stabStep = s.stabStep > 0.01f ? s.stabStep : 0.34f;
    // (upscale.hlsl: 0.03 up to 2x, 0.05 from 3x, the extra bounded by the samples' range - unbounded, at 2x beyond 0.02
    // the tiles' zone plate drifted over the frames (-0.12 dB at 0.025); bounded, 0.03 holds it and 0.04 not)
    float hr = k.ratio <= 2.0f ? 0.0f : k.ratio >= 3.0f ? 1.0f : k.ratio - 2.0f;
    k.historySharpen = s.historySharpen > 0.0f ? (0.03f + 0.02f * hr) * s.historySharpen : 0.0f;
    // (the anti-shimmer by the ratio unless set: 0.4 up to 2x, 0.2 from 3x - there it held back the new frame's detail,
    // the image slower to get sharp again after a turn, and the history's own detail is made up more)
    // (0.6 to 0.45 now, with the base share higher in slow motion - alphaSlow)
    float as = s.antiShimmer >= 0.0f ? s.antiShimmer : 0.6f - 0.15f * hr;
    k.antiShimmer = as > 0.9f ? 0.9f : as;
    // (the sharpening in the upscale, its own pass skipped: D3D12 without the comparison - set by the driver)
    k.fusedSharpen = 0.0f;
    k.rampLo = s.rampLo, k.rampHi = s.rampHi, k.alphaSlow = s.alphaSlow;
    // (the far share halved by 3x: there 8 pixels in 9 have no sample near each frame, and at 2x's far share their smooth
    // estimate is half of what a still pixel holds - harness, 3x: a pan's sharpness 0.73 -> 0.93 of the reference's, its
    // shimmer 3.79 -> 3.06, the still image 33.14 -> 33.40 dB and its shimmer 1.89 -> 1.56; the tiles 29.50 -> 29.37)
    k.shareFar *= 1.0f - 0.5f * hr;
    // (depth_stab, an experiment: far content at rest or slow steadier - farNear the nearness (1 - depth, ~ near /
    // distance) below which a pixel is far: depth_stab_from metres; in full from twice that)
    k.depthStab = s.depthStab < 0.0f ? 0.0f : s.depthStab > 1.0f ? 1.0f : s.depthStab;
    {
        float zn = fr.zNear > 0.0f ? fr.zNear : 0.1f, mpu = fr.metersPerUnit > 0.0f ? fr.metersPerUnit : 1.0f;
        k.farNear = zn * mpu / (s.depthStabFrom > 1e-4f ? s.depthStabFrom : 1e-4f);
    }
    k.sharpenMode = s.sharpenMode == 1 || s.sharpenMode == 2 ? (float)s.sharpenMode : 0.0f;
    k.upBits = (float)((s.tempBox ? 1 : 0) | (s.linBlend ? 2 : 0) | (s.linBlend == 2 || s.linBlend == 3 ? 8 : 0) | (s.linBlend == 3 || s.linBlend == 4 ? 16 : 0) |
                       (s.upThinLock ? 128 : 0));
    // (CAS at its default sharpness, 0.6 - as reconstructed: skipped, as Off - its pass' cost for a change hardly seen)
    if (k.sharpenMode == 0.0f && fabsf(s.sharpness - 0.6f) < 0.005f) k.sharpenMode = 2.0f;
}
