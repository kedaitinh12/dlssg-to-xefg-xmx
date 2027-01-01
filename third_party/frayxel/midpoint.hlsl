// Only the built-in presets use the refined grids. Keep the
// standalone half-flow and four-candidate full-resolution options unchanged.
#if defined(FX_RANKED_FLOW) && defined(FX_FLOW_ONLY)
#if (defined(FX_PERFORMANCE) && defined(FX_HALF_FLOW)) || (!defined(FX_PERFORMANCE) && !defined(FX_HALF_FLOW))
#define FX_REFINED_COMPOSE
#endif
#endif

// All coordinates are pixel-centered (top left = 0,0). RG = A->B, BA = B->A.
cbuffer Settings : register(b0) {
    uint2 size;
    uint coarsest;
    uint passValue; // compose: 1 for flow-only, gather: number of samples
    float4 weights[31];  // 8 x 12, 12 hidden biases, 12 output weights, scalar bias
};
#ifdef FX_FLOW_COARSE
// This variant is dispatched only for the first grid. Let the compiler
// remove the intermediate searches and all reads of the previous grid.
#define coarsest 1
#elif defined(FX_SPARSE_GRID)
// Only non-final pyramid levels with a prior and long edge > 400.
#define coarsest 0
#endif
Texture2D<float4> imageA : register(t0);
Texture2D<float4> imageB : register(t1);
Texture2D<float2> luma : register(t2);
Texture2D<float4> vectors : register(t3);
StructuredBuffer<uint> indices : register(t4);
SamplerState linearClamp : register(s0);
#ifdef __spirv__
// The native Vulkan experiment binds several storage formats to these
// write-only images. The host enables shaderStorageImageWriteWithoutFormat.
#define FX_STORE [[vk::image_format("unknown")]]
#else
#define FX_STORE
#endif
FX_STORE RWTexture2D<float2> nextLuma : register(u0);
FX_STORE RWTexture2D<float4> nextVectors : register(u1);
FX_STORE RWTexture2D<float4> outputImage : register(u2);

#ifdef FX_HDR
// HDR kernels are separate from SDR. The last padding float is 1 for
// linear scRGB and 2 for full-range PQ/BT.2020. Light unit = 80 cd/m^2.
bool isPQ() { return weights[30].w == 2.0; }

float3 linearLight(float3 code) {
    [branch] if (!isPQ()) return code;
    float3 p = pow(saturate(code), 32.0 / 2523.0);
    return 125.0 * pow(max(p - 3424.0/4096.0, 0) /
                       (2413.0/128.0 - (2392.0/128.0)*p), 16384.0/2610.0);
}

float3 outputCode(float3 light) {
    [branch] if (!isPQ()) return light;
    float3 p = pow(saturate(light / 125.0), 2610.0/16384.0);
    return pow((3424.0/4096.0 + (2413.0/128.0)*p) /
               (1.0 + (2392.0/128.0)*p), 2523.0/32.0);
}

// Only motion, cut and confidence metrics use bounded contrast. Signed
// wide-gamut components and highlights stay linear through all RGB blends.
float3 contrast(float3 light) {
    return light / (0.75 + abs(light));
}
float hdrLuma(float3 code) {
    if (isPQ()) return dot(code, float3(0.2627, 0.6780, 0.0593));
    float y = max(0, dot(code, float3(0.2126, 0.7152, 0.0722)));
    return sqrt(y / (1.0 + y));
}
#endif

[numthreads(8,8,1)]
void luminance(uint2 p : SV_DispatchThreadID) {
    if (any(p >= size)) return;
#ifdef FX_HDR
#ifdef FX_HALF_FLOW
    float2 uv = (2.0 * p + 1) / float2(coarsest, passValue);
    nextLuma[p] = float2(hdrLuma(imageA.SampleLevel(linearClamp, uv, 0).rgb),
                         hdrLuma(imageB.SampleLevel(linearClamp, uv, 0).rgb));
#else
    nextLuma[p] = float2(hdrLuma(imageA[p].rgb), hdrLuma(imageB[p].rgb));
#endif
#else
    const float3 coeff = float3(0.299, 0.587, 0.114);
#ifdef FX_HALF_FLOW
    // The first level is already half-size. Use the original dimensions
    // (including odd edges) and sample the centre of each 2x2 source block.
    float2 uv = (2.0 * p + 1) / float2(coarsest, passValue);
    nextLuma[p] = float2(dot(imageA.SampleLevel(linearClamp, uv, 0).rgb, coeff),
                         dot(imageB.SampleLevel(linearClamp, uv, 0).rgb, coeff));
#else
    nextLuma[p] = float2(dot(imageA[p].rgb, coeff), dot(imageB[p].rgb, coeff));
#endif
#endif
}

[numthreads(8,8,1)]
void shrink(uint2 p : SV_DispatchThreadID) {
    if (any(p >= size)) return;
    uint w, h;
    luma.GetDimensions(w, h);
    nextLuma[p] = luma.SampleLevel(linearClamp, (2.0 * p + 1) / float2(w,h), 0);
}

#ifdef FX_AUTO_CUT
// Outside the reachable displacement of a six-level search (and exactly
// representable in FP16). All grid cells carry the same marker on a cut.
static const float CUT_MOTION = 16384.0;
// One group per pair. Compare spatial change with distribution change: a
// fast pan can move every pixel while retaining the same luminance histogram.
groupshared int cutBins[16];
groupshared float4 cutStats[256];
groupshared uint cutCount[256];
[numthreads(16,16,1)]
void detectCut(uint2 p : SV_GroupThreadID, uint lane : SV_GroupIndex) {
    if (passValue) {
        if (!lane) nextLuma[uint2(0, 0)] = 0;
        return;
    }
    if (lane < 16) cutBins[lane] = 0;
    float2 uv = (p + 0.5) / 16.0;
    float2 light = saturate(luma.SampleLevel(linearClamp, uv, 0));
    float3 a = imageA.SampleLevel(linearClamp, uv, 0).rgb;
    float3 b = imageB.SampleLevel(linearClamp, uv, 0).rgb;
#ifdef FX_HDR
    if (!isPQ()) {
        a = contrast(a);
        b = contrast(b);
    }
#endif
    float delta = abs(light.x - light.y);
    cutStats[lane] = float4(a - b, delta);
    cutCount[lane] = delta > 0.08 ? 1 : 0;
    GroupMemoryBarrierWithGroupSync();
    uint2 bins = min(uint2(light * 16), 15);
    InterlockedAdd(cutBins[bins.x], 1);
    InterlockedAdd(cutBins[bins.y], -1);
    [unroll] for (uint stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) {
            cutStats[lane] += cutStats[lane + stride];
            cutCount[lane] += cutCount[lane + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (!lane) {
        int distance = 0;
        [unroll] for (uint j = 0; j < 16; ++j) distance += abs(cutBins[j]);
        float4 avg = cutStats[0] / 256;
        // A strong hue change can leave luminance almost unchanged.
        float tint = max(avg.r, max(avg.g, avg.b)) - min(avg.r, min(avg.g, avg.b));
        bool cut = (avg.w > 0.115 && cutCount[0] >= 140 && distance >= 108) || tint > 0.32;
        nextLuma[uint2(0, 0)] = float2(cut ? 1 : 0, 0);
    }
}
#endif

// A compact vector grid with one vector pair per 4x4 block. Grid spacing stays
// exactly four pixels even when the image has a partial block at the edge.
float4 atGrid(float2 p) {
    uint w, h;
    vectors.GetDimensions(w, h);
    return vectors.SampleLevel(linearClamp, (p + 0.5) / (4 * float2(w,h)), 0);
}

// Limit outliers to the middle two neighbours, i.e. a component-wise
// five-point median. Ease off near stationary regions and motion boundaries.
float4 consistentPrior(float2 p) {
    float4 v = atGrid(p);
    float4 a = atGrid(p - float2(4, 0)), b = atGrid(p + float2(4, 0));
    float4 c = atGrid(p - float2(0, 4)), d = atGrid(p + float2(0, 4));
    float4 lo = max(min(a,b), min(c,d)), hi = min(max(a,b), max(c,d));
    float4 median = clamp(v, min(lo,hi), max(lo,hi));
    float4 support = min(abs(a) + abs(b), abs(c) + abs(d));
    return lerp(v, median, saturate(min(support, abs(v))));
}

float2 patchCosts(float2 center, float2 delta, float spacing) {
#ifdef FX_FINE_GRID
    // Use the same nine taps for local and coarse motion candidates.
    const int extent = 1;
#else
    const int extent = 2;
#ifdef FX_SPARSE_GRID
    const bool sparse = true;
#else
    bool sparse = max(size.x, size.y) > 400;
#endif
#endif
    float2 cost = 0;
    [unroll] for (int y = -extent; y <= extent; y++) {
        [unroll] for (int x = -extent; x <= extent; x++) {
#ifndef FX_FINE_GRID
            if (sparse && ((x + y) & 1)) continue;
#endif
            float stepSize = spacing;
#ifdef FX_FINE_GRID
            // Reach across a fast silhouette on the axes, but keep the
            // diagonal samples closer to avoid picking up another layer.
            if (x * y == 0 && spacing > 3) stepSize = 12;
#endif
            float2 p = center + float2(x,y) * stepSize + 0.5;
            float2 a = luma.SampleLevel(linearClamp, p / size, 0);
            float2 b = luma.SampleLevel(linearClamp, (p + delta) / size, 0);
            cost += abs(a - b.yx);
        }
    }
#ifndef FX_FINE_GRID
    // Keep the penalty relative to a 25-tap cost on intermediate levels.
    // Preserve the generic shader's conditional scaling even when tap
    // selection is specialized. Folding it into the penalty changes ties.
    if (max(size.x, size.y) > 400) cost *= 25.0 / 13.0;
#endif
    return cost;
}

// A single-direction search needs only one component. The direction is a
// compile-time constant, so the unused component drops out of the shader.
float patchCost(float2 center, float2 delta, bool reverse, float spacing) {
    float2 cost = patchCosts(center, delta, spacing);
    return reverse ? cost.y : cost.x;
}

// Keep the anchor fixed so the neighbourhood does not depend on loop order.
void refineHalf(float2 p, bool reverse, float spacing, float strength,
                inout float2 best, inout float cost) {
    float2 anchor = best;
    [loop] for (int x = -1; x <= 1; ++x) {
        [loop] for (int y = -1; y <= 1; ++y) {
            if (x == 0 && y == 0) continue;
            float2 d = anchor + 0.5 * float2(x, y);
            float trial = patchCost(p, d, reverse, spacing) + strength * length(d);
            if (trial < cost) {
                cost = trial;
                best = d;
            }
        }
    }
}

#if defined(FX_FLOW_COARSE) || defined(FX_PROBE_BLEND)
void refineCoarse(float2 p, bool reverse, float spacing, float strength,
                  float2 inner, float innerCost, float staticCost,
                  inout float2 best, inout float cost) {
    // Recheck moving alternatives at least one grid cell away. Only
    // favour shorter motion if the refined patch also matches closely.
    // Small raw changes (especially in shadows) do not support a switch.
    if (staticCost >= 1 && any(inner != 0) && length(best - inner) >= 4) {
        refineHalf(p, reverse, spacing, strength, inner, innerCost);
        if (innerCost < 0.5 && innerCost < cost + 0.08 * (length(best) - length(inner))) {
            best = inner;
            cost = innerCost;
        }
    }
    // Refine a poor integer match before the next level doubles its error.
    if (cost > 1) refineHalf(p, reverse, spacing, strength, best, cost);
}
#endif

#ifdef FX_PAIRED_COARSE
#if defined(FX_WIDE_MOTION) && defined(FX_PAN_SUPPORT) && defined(FX_AUTO_CUT)
#define FX_GUARDED_PAN 1
#endif
// Both directions start at zero and visit the same 9x9 offsets in the same
// order. Read each pair of patches once, but keep independent winners and
// half-pixel refinements. Strict comparisons preserve ties, including zero.
float4 pairedCoarse(float2 p, out float4 local) {
    local = 0;
    float spacing = max(size.x, size.y) > 100 ? 1.85 : 1.5;
    const float strength = 0.003;
    float2 staticCost = patchCosts(p, 0, spacing);
    [branch] if (staticCost.x == 0) return 0;
    float2 cost = staticCost, innerCost = staticCost;
    float4 best = 0, inner = 0;
    [loop] for (int y = -4; y <= 4; ++y) {
        [loop] for (int x = -4; x <= 4; ++x) {
            float2 d = float2(x, y);
            float2 trial = patchCosts(p, d, spacing) + strength * length(d);
            if (max(abs(x), abs(y)) <= 2) {
                if (trial.x < innerCost.x) inner.xy = d;
                if (trial.y < innerCost.y) inner.zw = d;
                innerCost = min(innerCost, trial);
            }
            if (trial.x < cost.x) best.xy = d;
            if (trial.y < cost.y) best.zw = d;
            cost = min(cost, trial);
        }
    }
    refineCoarse(p, false, spacing, strength, inner.xy, innerCost.x, staticCost.x, best.xy, cost.x);
    refineCoarse(p, true, spacing, strength, inner.zw, innerCost.y, staticCost.y, best.zw, cost.y);
#ifdef FX_WIDE_MOTION
    // Rapid horizontal pans can exceed the +/-4 coarse search radius.
    // Keep each direction's refined local answer unless a distant match
    // beats it by at least 20% after paying a separate long-range penalty.
    local = best;
#ifdef FX_GUARDED_PAN
    const float trigger = 0.35, penalty = 0.05;
#else
    const float trigger = 1.0, penalty = 0.12;
#endif
    [branch] if (any(cost > trigger)) {
        float2 limit = cost * 0.8;
        float2 wideCost = limit;
        [loop] for (int row = -1; row <= 1; ++row) {
            [loop] for (int step = 5; step <= 10; ++step) {
                [loop] for (int side = -1; side <= 1; side += 2) {
                    float2 d = float2(step * side, row);
                    float2 trial = patchCosts(p, d, spacing) + strength * length(d) + penalty;
                    if (cost.x > trigger && trial.x < wideCost.x) best.xy = d;
                    if (cost.y > trigger && trial.y < wideCost.y) best.zw = d;
                    wideCost = min(wideCost, trial);
                }
            }
        }
    }
#endif
    return best;
}
#endif

#ifdef FX_PROBE_REUSE
// Keep one distinct alternative while visiting the existing search trials.
// If a new winner absorbs the runner, older discarded trials stay discarded.
void trackRunner(float2 d, float trial, float2 best, float cost,
                 inout float2 runner, inout float runnerCost) {
    bool distinct = dot(d - best, d - best) >= 9;
    if (trial < cost) {
        if (distinct) {
            runner = best;
            runnerCost = cost;
        } else if (dot(d - runner, d - runner) < 9) {
            runnerCost = 1e6;
        }
    } else if (distinct && trial < runnerCost) {
        runner = d;
        runnerCost = trial;
    }
}
#define TRACK_RUNNER trackRunner(d, trial, best, cost, runner, runnerCost)
float2 search(float2 p, float2 prior, bool reverse, out float2 runner, out float finalCost) {
    runner = 0;
    finalCost = -1; // Static early exit. A moving match can also cost exactly zero.
    float runnerCost = 1e6;
#else
#define TRACK_RUNNER
float2 search(float2 p, float2 prior, bool reverse) {
#endif
    // Use a single footprint for the entire search, including zero motion.
    // Fast motion uses diagonal offsets of (+/-7, +/-7) and axial offsets of 12.
    // Keep the 7x7 footprint for slow motion and thin stationary details.
#ifdef FX_FINE_GRID
    float spacing = dot(prior, prior) > 24.0 * 24.0 ? 7.0 : 3.0;
#else
    float spacing = max(size.x, size.y) > 100 ? 1.85 : 1.5;
#endif
    float2 best = 0;
    float strength = lerp(0.003, 0.12, saturate(length(prior)));
    float cost = patchCost(p, best, reverse, spacing);
#if defined(FX_FINE_GRID) && defined(FX_PROBE_TRIALS)
    // Offline only. A sentinel distinguishes early exits from a zero prediction.
    return cost == 0 ? float2(30000, 30000) : round(prior);
#endif
    // The static penalty also vanishes here. All trials are nonnegative
    // and ties keep the current winner, so no search can beat this match.
    [branch] if (cost == 0) return best;
    // Penalize false stops on a moving surface, but keep exact static matches.
    cost += strength * min(length(prior), 4) * saturate(cost * 8);
    float2 base = round(prior);
#ifdef FX_FINE_GRID
#ifdef FX_PERFORMANCE
    // Keep subpixel motion from the pyramid. Along with zero and the two
    // coarse cells below this gives four trials without an axial search.
    float interpolated = patchCost(p, prior, reverse, spacing);
    if (interpolated < cost) {
        cost = interpolated;
        best = prior;
    }
#else
    // Spend five trials on local refinement and two on distinct motion
    // layers. A smoothed prior can land between foreground and background.
    [loop] for (int i = 0; i < 5; ++i) {
        float2 offset = i == 0 ? float2(0, 0) :
                        i == 1 ? float2(1, 0) : i == 2 ? float2(-1, 0) :
                        i == 3 ? float2(0, 1) : float2(0, -1);
        float2 d = base + offset;
        float trial = patchCost(p, d, reverse, spacing) + strength * length(d - prior);
        if (trial < cost) {
            cost = trial;
            best = d;
        }
    }
#endif
    // Take the nearest coarse vector and the one diagonally across
    // the interpolation cell, without averaging the two velocities.
    float2 grid = (p + 0.5) / 8;
    [loop] for (int j = 0; j < 2; ++j) {
        float2 cell = floor(grid);
        if (j == 1) cell += sign(frac(grid) - 0.5);
        float4 v = atGrid(4 * (cell + 0.5) - 0.5);
        float2 d = 2 * (reverse ? v.zw : v.xy);
        float trial = patchCost(p, d, reverse, spacing) + 0.01 * min(length(d - prior), 4);
        if (trial < cost) {
            cost = trial;
            best = d;
        }
    }
#else
#ifdef FX_SPARSE_GRID
    const int radius = 1;
#else
    int radius = coarsest ? 4 : (max(size.x, size.y) > 400 ? 1 : 2);
#endif
#if defined(FX_FLOW_COARSE) || defined(FX_PROBE_BLEND)
    // The central 5x5 is already part of the 9x9 search. Keep its winner
    // in case a distant repeat looks better at integer coordinates.
    float2 inner = 0;
    float innerCost = cost;
    float staticCost = cost;
#endif
    [loop] for (int y = -radius; y <= radius; ++y) {
        [loop] for (int x = -radius; x <= radius; ++x) {
            float2 d = base + float2(x,y);
            float trial = patchCost(p, d, reverse, spacing) + strength * length(d - prior);
#if defined(FX_FLOW_COARSE) || defined(FX_PROBE_BLEND)
            if (max(abs(x), abs(y)) <= 2 && trial < innerCost) {
                inner = d;
                innerCost = trial;
            }
#endif
            TRACK_RUNNER;
            if (trial < cost) {
                cost = trial;
                best = d;
            }
        }
    }
#if defined(FX_FLOW_COARSE) || defined(FX_PROBE_BLEND)
    if (coarsest) {
        refineCoarse(p, reverse, spacing, strength, inner, innerCost, staticCost, best, cost);
    }
#else
    if (coarsest && cost > 1) refineHalf(p, reverse, spacing, strength, best, cost);
#endif

#ifndef FX_SPARSE_GRID
    // A slow prior can belong to the background. On one coarse level,
    // try 16 distant offsets around zero if local matching still fails.
    uint longEdge = max(size.x, size.y);
    if (!coarsest && longEdge > 100 && longEdge <= 200 && cost > 2 && dot(prior, prior) < 9) {
        [loop] for (int side = 0; side < 4; ++side) {
            [loop] for (int i = -2; i < 2; ++i) {
                float2 d = side < 2 ? float2(8, 4*i) : float2(-4*i, 8);
                if (side & 1) d = -d;
                // Every offset is at least five pixels from this prior:
                // the usual 0.08 * min(distance, 4) penalty is saturated.
                float trial = patchCost(p, d, reverse, spacing) + 0.32;
                TRACK_RUNNER;
                if (trial < cost) {
                    cost = trial;
                    best = d;
                }
            }
        }
    }

    // A thin moving surface can miss all four diagonal neighbours.
    // On one intermediate level, also sample one coarse grid step along
    // each axis. Only let faster motion challenge an uncertain local fit.
    if (!coarsest && longEdge > 200 && longEdge <= 400 && cost > 1) {
        float2 center = (p + 0.5) * 0.5 - 0.5;
        [loop] for (int k = 0; k < 4; ++k) {
            float2 direction = k < 2 ? float2(1, 0) : float2(0, 1);
            float4 v = atGrid(center + direction * ((k & 1) ? -4 : 4));
            float2 d = 2 * (reverse ? v.zw : v.xy);
            // Reserve axial propagation for motion beyond one grid cell.
            // Slow neighbours can follow a different part of a repeating surface.
            if (length(d) > max(length(prior) + 2, 4)) {
                float trial = patchCost(p, d, reverse, spacing) + 0.08 * min(length(d - prior), 4);
                TRACK_RUNNER;
                if (trial < cost) {
                    cost = trial;
                    best = d;
                }
            }
        }
    }
#endif

    // At a silhouette the interpolated prior can lie between two objects'
    // velocities. Try motion from four surrounding regions independently.
    if (!coarsest) {
        // Freeze the local cost before testing any neighbours. If the
        // 13-tap fit is poor, reach farther across a possible occlusion.
        // Use the tighter stencil at small scales to limit aliasing.
        float span = max(size.x, size.y) > 400 && cost > 1.0 ? 4.0 : 3.0;
        float2 cell = floor((p + 0.5) / 8 - 0.5);
        [loop] for (int i = 0; i < 4; ++i) {
            float2 corner = float2(i & 1, i >> 1);
            float2 neighbor = cell + 0.5 + (corner - 0.5) * span;
            float4 v = atGrid(4 * neighbor - 0.5);
            float2 d = 2 * (reverse ? v.zw : v.xy);
            // Keep the stronger penalty at small scales where repeated patterns alias.
            float penalty = max(size.x, size.y) > 400 && length(d) > length(prior) + 1 ? 0.02 : 0.08;
            float trial = patchCost(p, d, reverse, spacing) + penalty * min(length(d - prior), 4);
            TRACK_RUNNER;
            if (trial < cost) {
                cost = trial;
                best = d;
            }
        }
    }
#endif
#ifdef FX_PROBE_REUSE
    if (runnerCost == 1e6) runner = best;
    finalCost = cost;
#endif
#ifdef FX_HALF_REFINE
    // At half resolution a one-pixel change moves the full image by two.
    // Recheck the local match on each axis without the coarse prior penalty.
    float2 anchor = best;
    float score = patchCost(p, anchor, reverse, spacing);
    [loop] for (int j = 0; j < 4; ++j) {
        float2 axis = j < 2 ? float2(0.5, 0) : float2(0, 0.5);
        float2 d = anchor + ((j & 1) ? axis : -axis);
        float trial = patchCost(p, d, reverse, spacing);
        if (trial < score) {
            score = trial;
            best = d;
        }
    }
#endif
    return best;
}
#undef TRACK_RUNNER

#ifdef FX_PROBE_DUAL
// Offline only: use BA for an independent A->B hypothesis. Swap the input
// images to measure B->A without adding a texture to the runtime.
float2 alternateMotion(uint2 id, float2 p, float2 prior, float2 best) {
    uint edge = max(size.x, size.y);
    if (coarsest || edge <= 100) return best;
#ifdef FX_FINE_GRID
    float spacing = dot(prior, prior) > 24.0 * 24.0 ? 7.0 : 3.0;
#else
    float spacing = 1.85;
#endif
    if (patchCost(p, 0, false, spacing) == 0) return 0;
    float2 anchor = 2 * vectors[id / 2].zw;
    if (edge > 800) return anchor;
    bool seed = edge <= 200;
    if (!seed && length(anchor - best) < 3) return best;
    int radius = seed ? 4 : 1;
    float2 winner = best;
    float minimum = 1e6;
    [loop] for (int y = -radius; y <= radius; ++y) {
        [loop] for (int x = -radius; x <= radius; ++x) {
            float2 offset = float2(x, y);
            float2 motion = seed ? 2 * offset : anchor + offset;
            if (seed && length(motion - best) < 3) continue;
            float error = patchCost(p, motion, false, spacing);
            if (error < minimum) {
                minimum = error;
                winner = motion;
            }
        }
    }
    return winner;
}
#endif

#ifdef FX_PROBE_GATES
Texture2D<float4> alternatives : register(t5);
RWTexture2D<float4> nextAlternatives : register(u4);
void gateEstimate(uint2 id, float2 p, float4 prior);
#endif

#ifdef FX_GUARDED_PAN
// At most 32 votes in a 4x4 group. Pack the two directions in separate
// bytes and count reverse matches in the forward convention.
groupshared uint directionVotes;
uint panVote(float x) {
    return x >= 5 ? 1u : (x <= -5 ? 256u : 0u);
}

[numthreads(4,4,1)]
void estimate(uint2 id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    if (lane == 0) directionVotes = 0;
    GroupMemoryBarrierWithGroupSync();
    bool valid = all(id < (size + 3) / 4);
    bool cut = imageA[uint2(0, 0)].x != 0;
    float4 local = 0, trial = 0;
    uint a = 0, b = 0;
    if (valid && !cut) {
        float2 p = min(id * 4.0 + 1.5, float2(size) - 1);
        trial = pairedCoarse(p, local);
        a = panVote(trial.x);
        b = panVote(-trial.z);
        if (a + b != 0) InterlockedAdd(directionVotes, a + b);
    }
    // No lane may exit before both barriers, including partial edge groups.
    GroupMemoryBarrierWithGroupSync();
    if (!valid) return;
    uint plus = directionVotes & 255u, minus = directionVotes >> 8;
    uint winner = plus > minus ? 1u : 256u;
    // Reject ties symmetrically when the frame order is reversed.
    if (plus == minus || max(plus, minus) < FX_PAN_SUPPORT) winner = 0;
    if (a != winner) trial.xy = local.xy;
    if (b != winner) trial.zw = local.zw;
    nextVectors[id] = cut ? CUT_MOTION.xxxx : trial;
}
#else
#ifdef FX_PAIRED_COARSE
[numthreads(4,4,1)]
#else
[numthreads(8,8,1)]
#endif
void estimate(uint2 id : SV_DispatchThreadID) {
    if (any(id >= (size + 3) / 4)) return;
#ifdef FX_AUTO_CUT
    // The search does not need input RGB. Slot t0 holds the per-pair flag.
    [branch] if (imageA[uint2(0, 0)].x != 0) {
        nextVectors[id] = CUT_MOTION;
        return;
    }
#endif
    float2 p = min(id * 4.0 + 1.5, float2(size) - 1);
    float4 prior = 0;
    if (!coarsest) prior = 2 * consistentPrior((p + 0.5) * 0.5 - 0.5);
#ifdef FX_PAIRED_COARSE
    float4 local;
    nextVectors[id] = pairedCoarse(p, local);
#elif defined(FX_PROBE_GATES)
    gateEstimate(id, p, prior);
#elif defined(FX_PROBE_DUAL)
#ifdef FX_PROBE_REUSE
    float2 runner;
    float unused;
    float2 best = search(p, prior.xy, false, runner, unused);
    uint edge = max(size.x, size.y);
    float2 other = best;
    if (!coarsest && edge > FX_PROBE_REUSE / 2 && edge <= FX_PROBE_REUSE)
        other = runner;
    else if (edge > FX_PROBE_REUSE)
        other = alternateMotion(id, p, prior.xy, best);
    nextVectors[id] = float4(best, other);
#else
    float2 best = search(p, prior.xy, false);
    nextVectors[id] = float4(best, alternateMotion(id, p, prior.xy, best));
#endif
#elif defined(FX_FINE_GRID) && defined(FX_PROBE_COARSE)
    // Each 2x2 group of fine cells shares its nearest coarse vector.
    nextVectors[id] = 2 * vectors[id / 2];
#else
    nextVectors[id] = float4(search(p, prior.xy, false), search(p, prior.zw, true));
#endif
}

#endif

float difference(float3 a, float3 b) {
#ifdef FX_HDR
    float3 d = saturate(abs(contrast(a) - contrast(b)));
#else
    float3 d = abs(a - b);
#endif
    return max(d.r, max(d.g, d.b));
}

#if (defined(FX_FLOW_ONLY) || defined(FX_PROBE_BLEND)) && !defined(FX_HALF_FLOW) && !defined(FX_PERFORMANCE)
#define FX_STANDARD_FLOW
#endif
#if defined(FX_STANDARD_FLOW) && defined(FX_FLOW_ONLY) && (!defined(FX_HDR) || defined(FX_HDR_EDGES))
#define FX_EDGE_VISIBILITY
#ifndef FX_LEGACY_FUSION
#define FX_FIXED_EDGES
#endif
#endif

#ifdef FX_FIXED_EDGES
// At fractional phases a fused multiply-add can put a projection just
// outside the image. Keep the current fit in the rounding band, but don't
// promote a longer trajectory whose start is on the ambiguous boundary.
static const float borderEpsilon = 1e-4f;
bool insideForReplacement(float2 p) {
    return all(min(p, float2(size) - 1 - p) > borderEpsilon);
}
bool outside(float2 p) {
    return any(p < -borderEpsilon) || any(p > float2(size) - 1 + borderEpsilon);
}
#else
bool outside(float2 p) {
    return any(p < 0) || any(p > float2(size) - 1);
}
#endif

float2 motion(float2 p, bool reverse) {
#ifdef FX_HALF_FLOW
    // Interpolate geometry on the half-size grid, in full-size pixel units.
    float4 v = 2 * atGrid((p + 0.5) * 0.5 - 0.5);
#else
    float4 v = atGrid(p);
#endif
    return reverse ? v.zw : v.xy;
}

float3 colorAt(float2 p, bool reverse) {
    float2 uv = (p + 0.5) / size;
#ifdef FX_HDR
    // Hardware spatial filtering is in the supplied texture encoding.
    // Decode each sample before temporal interpolation or trajectory repair.
    return linearLight(reverse ? imageB.SampleLevel(linearClamp, uv, 0).rgb
                               : imageA.SampleLevel(linearClamp, uv, 0).rgb);
#else
    return reverse ? imageB.SampleLevel(linearClamp, uv, 0).rgb
                   : imageA.SampleLevel(linearClamp, uv, 0).rgb;
#endif
}

struct Candidate {
    float4 f0;
    float4 f1;
    float3 rgb;
    float2 opposite;
};

// Timed pure flow uses weights 121 and 122 for the first phase.
// x = distance from A, y = distance from B, both in units of the frame gap.
#ifdef FX_TIMED_PAIR
// Per-thread state, set before each inlined evaluation of the paired shader.
static float2 PHASE;
#elif defined(FX_TIMED)
#define PHASE weights[30].yz
#else
#define PHASE float2(0.5, 0.5)
#endif

Candidate warp(float2 p, bool reverse) {
    float distanceToSource = reverse ? PHASE.y : PHASE.x;
    // The opposite field points towards this source. Start there so an
    // edge moving across p need not start on the same layer in both frames.
#if defined(FX_HALF_FLOW) && defined(FX_TIMED)
    // Keep the sampled coordinates identical in the single, paired and RGB
    // variants. A contracted multiply-add can cross a sampler texel boundary.
    precise float2 start = p + distanceToSource * motion(p, !reverse);
    float2 initial = motion(start, reverse);
    precise float2 next = p - distanceToSource * initial;
#else
    float2 start = p + distanceToSource * motion(p, !reverse);
    float2 initial = motion(start, reverse);
    float2 next = p - distanceToSource * initial;
#endif
#ifdef FX_HALF_FLOW
    // Use a single correction on the coarser grid. The initial forward /
    // backward discrepancy estimates the miss for the existing fallback.
    float2 q = next;
    float miss = length(start - next);
#else
#ifdef XEMFG_REFINED // XeMFG: chosen while it runs, here and in the three places below
    float2 q = p - distanceToSource * motion(XEMFG_REFINED ? lerp(start, next, 0.55) : next, reverse);
#elif defined(FX_REFINED_COMPOSE)
    // Damp the second projection when the two samples straddle a silhouette.
    float2 q = p - distanceToSource * motion(lerp(start, next, 0.55), reverse);
#else
    float2 q = p - distanceToSource * motion(next, reverse);
#endif
    float2 v = motion(q, reverse);
    // Refinement can jump from a fast silhouette to the slower background.
    // Keep the longer trajectory only if it starts inside the source and
    // its squared trajectory error is within one pixel squared of the final fit.
    float2 firstError = start - next;
    float2 lastError = q + distanceToSource * v - p;
#ifdef FX_FIXED_EDGES
    bool canReplace = insideForReplacement(start);
#else
    bool canReplace = !outside(start);
#endif
    if (canReplace && length(start - p) > length(q - p) + 1 &&
        dot(firstError, firstError) <= dot(lastError, lastError) + 1) {
        q = start;
        v = initial;
    }
    float2 end = q + v;
    float2 back = motion(end, !reverse);
#endif
    Candidate c;
    float2 samplePos = q;
#if (defined(FX_FLOW_ONLY) || defined(FX_PROBE_BLEND)) && !defined(FX_REFINED_COMPOSE)
    // Blend the bilinear phase with smoothstep on moving surfaces. Keep the
    // same two texels per axis and reflect the adjusted position as a pair.
    float2 f = frac(q);
#ifdef XEMFG_SHARP // XeMFG: not beside a sharp read, nor with the refined composition
    if (weights[1].x == 0.0 && !XEMFG_REFINED)
#endif
    samplePos += 0.6 * saturate(0.25 * length(q - p)) * f * (1 - f) * (2 * f - 1);
#endif
#ifdef FX_TIMED
    // Solve p = (1-t)*A + t*B for the opposite endpoint.
    float other = reverse ? PHASE.x : PHASE.y;
    c.opposite = p + (p - samplePos) * (other / distanceToSource);
#else
    c.opposite = 2 * p - samplePos;
#endif
#ifdef XEMFG_SHARP // XeMFG: src/standalone/shaders/Frayxel.hlsli
    c.rgb = sharpColor(samplePos, reverse);
#else
    c.rgb = colorAt(samplePos, reverse);
#endif
#ifdef FX_HALF_FLOW
    // Only the pure-flow composer consumes these candidates.
    c.f0 = float4(0, 0, min(miss, 4), 0);
    c.f1 = float4(0, 0, 0, outside(q));
#else
    c.f0 = float4(difference(c.rgb, colorAt(end, !reverse)),
                  min(length(v + back) / (1 + 0.1 * length(v)), 4),
                  min(length(q + v * distanceToSource - p), 4), min(length(v) / 16, 4));
    c.f1 = float4(outside(end), 0, 0, outside(q));
#endif
    return c;
}

// At t=0.5 a constant-velocity trajectory has endpoints q and 2*p-q.
// Each independent warp suggests one such trajectory. Only correct the
// weaker side if the better pair also beats the original color agreement.
float repairWeight(float error, float otherError, float disagreement) {
    float margin = min(otherError, disagreement) - error;
    // A 1/16 color advantage is enough to favor the better trajectory.
    // Fade the correction when even the better match is unreliable.
#ifdef FX_CUSTOM_PHASES
    float weight = saturate(16 * margin) * saturate(1 - 3 * error);
    // Beyond the outermost fixed 6x phase, converge to the nearest
    // unmodified warp. Otherwise repair can leak B even as t tends to 0.
    return weight * saturate(6 * min(PHASE.x, PHASE.y));
#else
    return saturate(16 * margin) * saturate(1 - 3 * error);
#endif
}

float2 repairPair(inout Candidate a, inout Candidate b, float delta) {
    float3 fromA = colorAt(a.opposite, true);
    float3 fromB = colorAt(b.opposite, false);
    float mismatch = difference(a.rgb, b.rgb);
    // A clamped sample must never provide evidence for a replacement.
    float errA = (a.f1.w > 0 || outside(a.opposite)) ? 1 : difference(a.rgb, fromA);
    float errB = (b.f1.w > 0 || outside(b.opposite)) ? 1 : difference(b.rgb, fromB);
#ifdef FX_STANDARD_FLOW
    float replaceA = repairWeight(errB, errA, mismatch);
    float replaceB = repairWeight(errA, errB, mismatch);
    // A donor trajectory can match the color of a different surface.
    // Discount misses beyond one pixel unless either endpoint match or
    // the stationary samples already agree (including fixed HUD strokes).
    float uncertainty = saturate(16 * min(delta, min(errA, errB)) - 0.25);
    replaceA *= 1 - uncertainty * saturate(0.25 * b.f0.z - 0.25);
    replaceB *= 1 - uncertainty * saturate(0.25 * a.f0.z - 0.25);
    a.rgb = lerp(a.rgb, fromB, replaceA);
    b.rgb = lerp(b.rgb, fromA, replaceB);
#else
    a.rgb = lerp(a.rgb, fromB, repairWeight(errB, errA, mismatch));
    b.rgb = lerp(b.rgb, fromA, repairWeight(errA, errB, mismatch));
#endif
    // Reuse both opposite samples after repair. At the frame edge these
    // measure agreement with the clamped colors, not geometric visibility.
    float2 residual = float2(difference(a.rgb, fromA), difference(b.rgb, fromB));
#if defined(FX_FLOW_ONLY) || defined(FX_PROBE_BLEND)
    // Use both ends of each trajectory when the repaired warps disagree.
    // Keep the pre-blend residual for scoring. Error 1 also marks clamped
    // samples, which must not feed color back into the visible image.
    float support = 0.05 + 0.25 * saturate(4 * difference(a.rgb, b.rgb));
#ifdef FX_CUSTOM_PHASES
    support *= saturate(6 * min(PHASE.x, PHASE.y));
#endif
    a.rgb = lerp(a.rgb, fromA, errA < 1 ? support : 0);
    b.rgb = lerp(b.rgb, fromB, errB < 1 ? support : 0);
#endif
    return residual;
}

// Protect fixed near-white strokes. Matching a single pixel would also
// lock moving, repeated textures to the screen during a camera pan.
bool nearWhite(float3 a, float3 b) {
    // Allow the background to differ slightly behind antialiased glyphs.
#ifdef FX_HDR
    // Bright specular surfaces can have very similar bounded contrast.
    return all(min(a,b) >= 0.85) && all(abs(a-b) < 0.04);
#else
    return all(min(a,b) >= 0.85) && difference(a,b) < 0.125;
#endif
}

bool stableWhite(int2 p) {
    if (any(p < 0) || any(p >= int2(size))) return false;
    // Require a brighter anchor so that pale moving grids remain eligible.
#ifdef FX_HDR
    return all(min(imageA[p].rgb, imageB[p].rgb) >= (isPQ() ? 0.48 : 0.95));
#else
    return all(min(imageA[p].rgb, imageB[p].rgb) >= 0.95);
#endif
}

#ifdef FX_STANDARD_FLOW
// A one-pixel reticle may have no matching neighbour. Require stable, bright
// ink and rule out repeated patterns that align after a camera pan.
bool colorStroke(uint2 p, float3 left, float3 right, float delta) {
#ifdef FX_HDR
    if (any(abs(left-right) > 0.04)) return false;
#endif
    [branch] if (delta <= 0.004) {
        float3 ink = (left + right) * 0.5;
        float hi = max(ink.r, max(ink.g, ink.b));
        float lo = min(ink.r, min(ink.g, ink.b));
        [branch] if (hi >= 0.875 && hi - lo >= 0.60) {
            float4 flow = atGrid(p);
            float forward = difference(left, colorAt(p + flow.xy, true));
            float backward = difference(right, colorAt(p + flow.zw, false));
            return max(forward, backward) > 0.12;
        }
    }
    return false;
}
#endif

#ifdef FX_FIXED_EDGES
// A rounding difference in a stationary blend is not a new donor.
bool needsBorderRepair(float3 a, float3 b, float3 raw) {
    return any(max(abs(a - raw), abs(b - raw)) > 1e-6f);
}

// Edge differences must all be in the same metric, including the signed
// spatial gradients. In particular, never decode a difference of PQ codes.
float3 edgeMetric(float3 code) {
#ifdef FX_HDR
    return contrast(linearLight(code));
#else
    return code;
#endif
}
float edgeMax(float3 d) {
    d = abs(d);
    return max(d.r, max(d.g, d.b));
}
// A single matching edge can also be part of a moving texture. Require
// agreement at more than one neighbour before restoring a fixed stroke.
float fixedEdgeWeight(int2 p, float delta) {
    float3 a = edgeMetric(imageA[p].rgb), b = edgeMetric(imageB[p].rgb);
    float evidence = 0, stable = 0;
    [unroll] for (int i = 0; i < 4; ++i) {
        int2 offset = i == 0 ? int2(1, 0) : i == 1 ? int2(-1, 0) :
                      i == 2 ? int2(0, 1) : int2(0, -1);
        int2 q = clamp(p + offset, int2(0, 0), int2(size) - 1);
        float3 u = edgeMetric(imageA[q].rgb), v = edgeMetric(imageB[q].rgb);
        stable += saturate((0.105 - edgeMax(u - v)) * 17);
        float edge = min(edgeMax(a - u), edgeMax(b - v));
        float disagreement = edgeMax((a - u) - (b - v));
        evidence = max(evidence, edge - 1.4 * disagreement - 0.65 * delta);
    }
    return saturate((evidence - 0.045) * 12) * saturate((stable - 1.4) * 0.82);
}
#endif

#ifdef FX_EDGE_VISIBILITY
// A pan can move one source outside the image. Infer the visible side from
// a three-point median in a strip that still has local motion support.
float3 resolveBorder(float2 p, float3 base, float delta, float warped) {
    float2 dist = min(p, float2(size)-1-p);
    float d = min(dist.x,dist.y);
    float2 axis = dist.x <= dist.y ? float2(p.x * 2 < size.x ? 1 : -1,0) :
                                    float2(0,p.y * 2 < size.y ? 1 : -1);
    float2 anchor = p + axis * max(0,40-d);
    float2 side = axis.yx * 48;
    float4 mid = atGrid(anchor);
    float4 lo = atGrid(anchor-side), hi = atGrid(anchor+side);
    float4 v = clamp(mid, min(lo,hi), max(lo,hi));
    float2 speed = float2(dot(v.xy,axis),dot(v.zw,axis));
    bool useB = speed.x > speed.y;
    float2 inward = useB ? v.xy : v.zw;
    float phase = useB ? PHASE.x : PHASE.y;
    float inv = useB ? PHASE.y : PHASE.x;
    float depth = max(speed.x,speed.y)*phase - d;
    float strength = saturate(1 + depth * 0.20) * saturate((80 - d) / 24)
                   * saturate((abs(speed.x-speed.y)-1) * 0.25);
#ifdef FX_CUSTOM_PHASES
    strength *= saturate(6 * min(phase,inv));
#endif
    // Motion parallel to this edge does not expose a fresh strip.
    float normal = max(0, max(speed.x,speed.y));
    float tangent = abs(dot(inward,axis.yx));
    float aligned = saturate((normal - 1.6*tangent) / (0.4*normal+0.001));
    strength *= aligned * saturate((normal - 2)*0.20);
    // Farther extrapolation is less reliable, especially away from t=0.5.
    float len = length(inward);
    float flight = len * inv;
    float off = saturate(abs(phase - 0.5) * 4);
    strength *= 1 - off * saturate((flight - 68) / 48);
    strength *= saturate(2.30 - flight / 57);
    float2 src = p + inward * inv;
    [branch] if (strength <= 0 || outside(src) || outside(anchor+inward)) return base;
    float2 back = motion(anchor+inward,useB);
    float consistent = saturate(1.45-length(inward+back)/(4+0.43*len));
    // Avoid propagating an unrelated layer across a motion boundary.
    float2 spread = useB ? (lo.xy-hi.xy) : (lo.zw-hi.zw);
    float stable = saturate(1.8-length(spread)/(4+0.28*len));
    float2 f = frac(src);
    src += 0.6 * saturate(0.25 * flight) * f * (1-f) * (2*f-1);
    float3 donor = colorAt(src,useB);
    // Inward and return motion can agree even when the donor belongs to
    // another object. Reject large chroma changes and transfer only light.
#ifdef FX_HDR
    float3 deltaRGB = contrast(donor) - contrast(base);
#else
    float3 deltaRGB = donor - base;
#endif
    float low = min(deltaRGB.r, min(deltaRGB.g, deltaRGB.b));
    float high = max(deltaRGB.r, max(deltaRGB.g, deltaRGB.b));
    float chroma = high - low;
    float light = dot(deltaRGB, float3(0.25,0.5,0.25));
    float cap = min(0.028 + 0.14 * consistent, 0.016 + 2.0 * delta + 0.06 * consistent);
    strength *= 0.48+0.52*stable;
    strength *= saturate((0.22-chroma)*8.0);
    strength *= 0.35 + 0.65 * consistent;
    // A wrong phase becomes more costly as the two endpoints move apart.
    // On a continuous surface the inward flow should be nearly affine over
    // the strip, and the correction should leave chroma almost unchanged.
    float2 bend = useB ? mid.xy-0.5*(lo.xy+hi.xy) : mid.zw-0.5*(lo.zw+hi.zw);
    float surface = saturate(1.65 - 0.35*inv*length(bend) - 0.10*inv*length(inward+back) - 16*chroma);
    // Else require evidence of a bad initial warp and a plausible replacement.
    float split = saturate(warped*9);
    float nearBase = saturate(1.50-7*abs(light));
    float support = max(surface, (0.12+0.88*split)*(0.12+0.88*nearBase));
    float risk = saturate((len-20)/56) * saturate(5*phase*inv);
    strength *= lerp(1.0, support, risk);

    // Keep channel differences intact by sharing the available headroom.
#ifdef FX_HDR
    // Estimate confidence in bounded contrast, then apply a neutral offset
    // in linear light. Stay between the two colors in every channel, even
    // above reference white and for negative scRGB components.
    float3 diff = donor - base;
    float lower = min(0, max(diff.r, max(diff.g, diff.b)));
    float upper = max(0, min(diff.r, min(diff.g, diff.b)));
    float gain = min(1.0, cap / max(abs(light), 1e-6)) * strength;
    return base + clamp(dot(diff, float3(0.25,0.5,0.25)) * gain, lower, upper);
#else
    float lower = -min(base.r,min(base.g,base.b));
    float upper = 1-max(base.r,max(base.g,base.b));
    return base + clamp(clamp(light,-cap,cap)*strength,lower,upper);
#endif
}
#endif

float2 candidates(uint2 p, out Candidate a, out Candidate b, out float3 raw) {
    a = warp(p, false);
    b = warp(p, true);
#ifndef FX_STANDARD_FLOW
    // Preserve the original sample order for model and low-cost variants.
    float2 residual = repairPair(a, b, 0);
#endif
    float3 left = imageA[p].rgb;
    float3 right = imageB[p].rgb;
#ifdef FX_HDR
    left = linearLight(left);
    right = linearLight(right);
#endif
#ifdef FX_STANDARD_FLOW
    float2 residual = repairPair(a, b, difference(left, right));
#endif
#ifdef FX_TIMED
    raw = left * PHASE.y + right * PHASE.x;
#else
    raw = (left + right) * 0.5;
#endif
    a.f1.yz = float2(difference(a.rgb, b.rgb), difference(left, right));
    b.f1.yz = a.f1.yz;
#ifdef FX_STANDARD_FLOW
    [branch] if (colorStroke(p, left, right, a.f1.z)) {
        a.rgb = b.rgb = raw;
    }
#endif
    [branch] if (nearWhite(left, right)) {
        int2 q = int2(p);
        if (stableWhite(q + int2(1,0)) || stableWhite(q - int2(1,0)) ||
            stableWhite(q + int2(0,1)) || stableWhite(q - int2(0,1))) {
            // Mask both warped candidates in training and inference.
            a.f1.w = b.f1.w = 1;
            // Both candidates and the fallback now have the same color.
            a.rgb = b.rgb = raw;
            a.f1.y = b.f1.y = 0;
        }
    }
    return residual;
}

float hiddenScore(float4 h, int k) {
    float4 activation = 2.0 / (1.0 + exp(-2.0 * clamp(h, -10, 10))) - 1.0;
    return dot(activation, weights[27+k]);
}

float2 scores(Candidate a, Candidate b) {
    float2 result = weights[30].xx;
    [unroll] for (int k = 0; k < 3; ++k) {
        // The two colour differences are identical in both directions.
        // The last feature is zero for valid candidates. Mask invalid
        // scores after the shared evaluation, including the HUD case.
        float4 common = weights[24+k] + a.f1.y * weights[15+k] + a.f1.z * weights[18+k];
        float4 ha = common + a.f1.x * weights[12+k];
        float4 hb = common + b.f1.x * weights[12+k];
        [unroll] for (int i = 0; i < 4; ++i) {
            ha += a.f0[i] * weights[i*3+k];
            hb += b.f0[i] * weights[i*3+k];
        }
        result += float2(hiddenScore(ha, k), hiddenScore(hb, k));
    }
    return float2(a.f1.w > 0 ? -1e9 : result.x, b.f1.w > 0 ? -1e9 : result.y);
}

#ifdef FX_TIMED
// Distinct entry point prevents silently using a midpoint-only shader.
#define compose composeAt
#endif
#if defined(FX_TIMED_PAIR) || defined(FX_PACK_RGB)
float4 composeColor(uint2 id) {
#else
[numthreads(8,8,1)]
void compose(uint2 id : SV_DispatchThreadID) {
    if (any(id >= size)) return;
#endif
#if defined(FX_AUTO_CUT) && (!defined(FX_TIMED_PAIR) || defined(FX_PACK_RGB))
    // Reuse the initial warp sample. Half flow doubles the marker.
    // Hold A at the tie and choose the nearer endpoint otherwise.
    [branch] if (motion(id, false).x >= CUT_MOTION) {
        float4 endpoint = float4(PHASE.x <= 0.5 ? imageA[id].rgb : imageB[id].rgb, 1);
#if defined(FX_TIMED_PAIR) || defined(FX_PACK_RGB)
        return endpoint;
#else
        outputImage[id] = endpoint;
        return;
#endif
    }
#endif
#if defined(FX_FLOW_ONLY) && !defined(FX_HALF_FLOW) && !defined(FX_PACK_RGB) && !defined(FX_GROUP_FALLBACK)
    // With both sampled vectors zero, every refinement stays at this pixel.
    // Equal endpoint colors then make repair, HUD protection and fallback
    // identical for every phase. Do not infer stillness from color alone.
    float3 fixedColor = imageA[id].rgb;
    [branch] if (all(atGrid(id) == 0) && all(fixedColor == imageB[id].rgb)) {
#ifdef FX_TIMED_PAIR
        return float4(fixedColor, 1);
#else
        outputImage[id] = float4(fixedColor, 1);
        return;
#endif
    }
#endif
    Candidate a, b;
    float3 raw;
    float2 residual = candidates(id, a, b, raw);
#ifdef FX_TIMED
    float3 rgb = a.rgb * PHASE.y + b.rgb * PHASE.x;
#else
    float3 rgb = (a.rgb + b.rgb) * 0.5;
#endif
#ifdef FX_FLOW_ONLY
    // Blend absolute and relative residual contrast. The floor limits the
    // influence of quantization noise when both colors are a close match.
    float diff = residual.y - residual.x;
#ifdef XEMFG_REFINED
    const float residualWeight = XEMFG_REFINED ? 0.25 : 0.175;
#elif defined(FX_REFINED_COMPOSE)
    const float residualWeight = 0.25;
#else
    const float residualWeight = 0.175;
#endif
    float bias = residualWeight * (clamp(4 * diff, -1, 1) + diff / (residual.x + residual.y + 0.04));
#ifdef FX_TIMED
    // Bound the correction so neither source gets a negative coefficient.
    bias *= 2 * min(PHASE.x, PHASE.y);
#endif
    rgb += bias * (a.rgb - b.rgb);
    // Compatible endpoint predictions lie on opposite sides of the midpoint.
    // Reduce trust when the two paths disagree or either misses the midpoint.
#ifdef FX_TIMED
    float2 separation = 2 * (PHASE.x * (a.opposite - id) + PHASE.y * (b.opposite - id));
#else
    float2 separation = (a.opposite - id) + (b.opposite - id);
#endif
    float miss = max(max(a.f0.z, b.f0.z), 0.25 * length(separation));
    // Avoid washing out thin strokes for small fitting errors.
    float error = min(residual.x, residual.y);
    float limit = 0.10 + 0.40 * saturate(0.5 * miss + 2 * error - 0.25);
#ifdef XEMFG_REFINED
    limit *= XEMFG_REFINED ? 1.0 + 0.65 * saturate(1.0 - 3.0 * a.f1.z) : 1.0;
#elif defined(FX_REFINED_COMPOSE)
    // A poor fit can rely more on the unwarped blend if both inputs agree.
    limit *= 1.0 + 0.65 * saturate(1.0 - 3.0 * a.f1.z);
#endif
    float fallback = limit * saturate(4 * error) * saturate(miss);
    rgb = lerp(rgb, raw, fallback);
#ifdef FX_FIXED_EDGES
    // Restore only conspicuous errors that neither motion projection explains.
    float delta = a.f1.z;
#ifdef FX_HDR
    // Similar contrast alone cannot distinguish moving specular highlights.
    delta = max(delta, edgeMax(linearLight(imageA[id].rgb) - linearLight(imageB[id].rgb)));
#endif
    [branch] if (delta < 0.072 && difference(rgb, raw) > 0.045 + delta) {
        float4 v = atGrid(id);
        float fa = difference(colorAt(id + v.xy, true), raw);
        float fb = difference(colorAt(id + v.zw, false), raw);
        float trust = saturate((min(fa, fb) - 0.030 - delta) * 20);
        [branch] if (trust > 0)
            rgb = lerp(rgb, raw, trust * fixedEdgeWeight(int2(id), delta));
    }
#endif
#ifdef FX_EDGE_VISIBILITY
    // Work after fixed-edge restoration, relative to the final standard RGB.
    // Respect protected strokes and the stationary shortcut.
    [branch] if (any(min(id, size-1-id) < 80) && all(size >= 192)) {
#ifdef FX_FIXED_EDGES
        [branch] if (needsBorderRepair(a.rgb, b.rgb, raw))
#else
        [branch] if (any(a.rgb != raw) || any(b.rgb != raw))
#endif
            rgb = resolveBorder(id, rgb, a.f1.z, a.f1.y);
    }
#endif
#else
    // When both warps equal the raw midpoint, every blend gives that colour.
    [branch] if (passValue == 0 && (a.f1.y != 0 || any(a.rgb != raw))) {
        float3 s = float3(scores(a, b), 0);
        float3 alpha = exp(s - max(0, max(s.x, s.y)));
        alpha /= alpha.x + alpha.y + alpha.z;
        rgb = a.rgb * alpha.x + b.rgb * alpha.y + raw * alpha.z;
    }
#endif
#ifdef FX_HDR
    rgb = outputCode(rgb);
#endif
#if defined(FX_TIMED_PAIR) || defined(FX_PACK_RGB)
    return float4(rgb, 1);
#else
    outputImage[id] = float4(rgb, 1);
#endif
}

#ifdef FX_TIMED_PAIR
// Evaluate two phases together so the compiler can reuse both source pixels
// and the initial flow sample. Keep the dedicated midpoint path for even rates.
FX_STORE RWTexture2D<float4> mirroredImage : register(u4);
[numthreads(16,4,1)]
void composeAt(uint2 id : SV_DispatchThreadID) {
    if (any(id >= size)) return;
#ifdef FX_AUTO_CUT
    // Both requested times can be on the same side of a cut. Hold A at the tie.
    [branch] if (motion(id, false).x >= CUT_MOTION) {
#ifdef FX_CUSTOM_PHASES
        float3 a = imageA[id].rgb, b = imageB[id].rgb;
        outputImage[id] = float4(weights[30].y <= 0.5 ? a : b, 1);
        mirroredImage[id] = float4(weights[0].x <= 0.5 ? a : b, 1);
#else
        outputImage[id] = float4(imageA[id].rgb, 1);
        mirroredImage[id] = float4(imageB[id].rgb, 1);
#endif
        return;
    }
#endif
    PHASE = weights[30].yz;
    outputImage[id] = composeColor(id);
    // Supply the other phase as an independent constant, as in two
    // dispatches. Swizzling the first here changes rounding on the T600.
    PHASE = weights[0].xy;
    mirroredImage[id] = composeColor(id);
}
#endif

#ifdef FX_PACK_RGB
// Four RGB pixels occupy three RGBA8 texels. Keep the original UNORM
// conversion at the UAV store, including the rounding of every channel.
groupshared float3 firstRgb[64];
#ifdef FX_TIMED_PAIR
groupshared float3 lastRgb[64];
#endif

float4 packedChannels(float3 a, float3 b, uint lane) {
    if (lane == 0) return float4(a, b.r);
    if (lane == 1) return float4(a.gb, b.rg);
    return float4(a.b, b);
}

#ifdef FX_TIMED_PAIR
[numthreads(16,4,1)]
#else
[numthreads(8,8,1)]
#endif
void packRgb(uint2 id : SV_DispatchThreadID, uint index : SV_GroupIndex) {
    // Even padding lanes must reach the barrier. Clamp only the input
    // coordinate and discard any row padding during CPU readback.
    uint2 p = min(id, size - 1);
#ifdef FX_TIMED_PAIR
    PHASE = weights[30].yz;
#endif
    firstRgb[index] = composeColor(p).rgb;
#ifdef FX_TIMED_PAIR
    PHASE = weights[0].xy;
    lastRgb[index] = composeColor(p).rgb;
#endif
    GroupMemoryBarrierWithGroupSync();
    uint lane = id.x & 3;
    if (lane == 3 || any(id >= size)) return;
    uint2 dst = uint2(id.x - (id.x >> 2), id.y);
    outputImage[dst] = packedChannels(firstRgb[index], firstRgb[index + 1], lane);
#ifdef FX_TIMED_PAIR
    mirroredImage[dst] = packedChannels(lastRgb[index], lastRgb[index + 1], lane);
#endif
}
#endif

struct Record {
    float4 a0, a1, b0, b1;
    float3 left, right, raw;
};
RWStructuredBuffer<Record> records : register(u3);

[numthreads(64,1,1)]
void gather(uint index : SV_DispatchThreadID) {
    if (index >= passValue) return;
    uint pixel = indices[index];
#ifdef FX_PROBE_FLOW
    // Offline diagnostics only. Preserve the sample record stride and DLL interface.
    Record r = (Record)0;
    uint2 p = uint2(pixel % size.x, pixel / size.x);
    r.a0 = atGrid(p);
    r.a1 = vectors[p / 4];
#ifdef FX_PROBE_GATES
    r.b0 = alternatives[p / 4];
#endif
#else
    Candidate a, b;
    float3 raw;
    uint2 p = uint2(pixel % size.x, pixel / size.x);
    float2 residual = candidates(p, a, b, raw);
    Record r = {a.f0, a.f1, b.f0, b.f1, a.rgb, b.rgb, raw};
#ifdef FX_PROBE_BLEND
    // Test-only inputs for an independent CPU check of the flow-only blend.
    r.a1 = float4(residual, a.opposite - p);
    r.b1.zw = b.opposite - p;
#endif
#endif
    records[index] = r;
}

#ifdef FX_PIXEL_ART
// Optional post-pass for a single, rigid piece of artwork over a flat
// background. A group owns a disjoint 128x128 output tile. Only its search
// extends beyond the tile. Rejected tiles keep the normal flow output.
RWTexture2D<float4> secondFrame : register(u4);
RWTexture2D<float4> thirdFrame : register(u5);
RWTexture2D<float4> fourthFrame : register(u6);
RWTexture2D<float4> fifthFrame : register(u7);
groupshared int2 hintLo, hintHi, changeLo, changeHi;
groupshared int2 loA, hiA, loB, hiB;
groupshared uint invalid;

#define EXTEND_BOX(lo, hi, p) { InterlockedMin(lo.x, p.x); InterlockedMin(lo.y, p.y); \
                                InterlockedMax(hi.x, p.x); InterlockedMax(hi.y, p.y); }

float3 spritePixel(int2 p, int2 offset, int2 first, int2 last, float3 bg) {
    if (any(p < changeLo) || any(p > changeHi)) return imageA[p].rgb;
    int2 src = p - offset;
    if (any(src < first) || any(src > last)) return bg;
    return imageA[src].rgb;
}

void putSprite(uint i, uint2 dst, float4 color) {
    if (i == 1) outputImage[dst] = color;
    else if (i == 2) secondFrame[dst] = color;
    else if (i == 3) thirdFrame[dst] = color;
    else if (i == 4) fourthFrame[dst] = color;
    else fifthFrame[dst] = color;
}

[numthreads(16,16,1)]
void sprite(uint2 tile : SV_GroupID, uint2 local : SV_GroupThreadID, uint lane : SV_GroupIndex) {
#ifdef FX_AUTO_CUT
    if (vectors[uint2(0, 0)].x != 0) return;
#endif
    if (!lane) {
        hintLo = changeLo = loA = loB = int2(size);
        hintHi = changeHi = hiA = hiB = -1;
        invalid = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    // coarsest is the downsampling factor of the selected luminance level.
    int2 origin = int2(tile) * 128;
    int2 minHint = int2(size), maxHint = -1;
    [unroll] for (int y = -128; y <= 128; y += 128) {
        [unroll] for (int x = -128; x <= 128; x += 128) {
            int2 p = origin + int2(local) * 8 + int2(x,y);
            if (all(p >= 0) && all(p < int2(size))) {
                float2 l = luma[p / int(coarsest)];
                if (l.x != l.y) {
                    minHint = min(minHint, p);
                    maxHint = max(maxHint, p);
                }
            }
        }
    }
    if (any(maxHint - minHint > 96)) InterlockedOr(invalid, 1);
    else if (maxHint.x >= 0) {
        EXTEND_BOX(hintLo, hintHi, minHint)
        EXTEND_BOX(hintLo, hintHi, maxHint)
    }
    GroupMemoryBarrierWithGroupSync();
    if (invalid || hintHi.x < 0 || any(hintHi - hintLo > 96)) return;

    // Find the exact changed rectangle, including antialiasing or small
    // details missed by the coarse pass. Reject clipped objects.
    int2 start = max(0, hintLo - 12);
    int2 stop = min(int2(size), hintHi + 20);
    for (int j = start.y + local.y; j < stop.y; j += 16) {
        for (int i = start.x + local.x; i < stop.x; i += 16) {
            int2 p = int2(i,j);
            if (any(imageA[p].rgb != imageB[p].rgb)) EXTEND_BOX(changeLo, changeHi, p)
        }
    }
    GroupMemoryBarrierWithGroupSync();
    int2 first = changeLo, last = changeHi;
    if (any(first > last) || any(first <= start) || any(last >= stop-1) ||
        any(last - first >= 96)) return;

    int2 center = (first + last) / 2;
    float3 top = imageA[int2(center.x, first.y-1)].rgb;
    float3 bottom = imageA[int2(center.x, last.y+1)].rgb;
    float3 left = imageA[int2(first.x-1, center.y)].rgb;
    float3 right = imageA[int2(last.x+1, center.y)].rgb;
    float3 bg = all(top == left) || all(top == right) ? top : bottom;
    if ((int)all(bg == top) + (int)all(bg == bottom) +
        (int)all(bg == left) + (int)all(bg == right) < 3) return;

    for (int y0 = first.y + local.y; y0 <= last.y; y0 += 16) {
        for (int x0 = first.x + local.x; x0 <= last.x; x0 += 16) {
            int2 p = int2(x0,y0);
            if (any(imageA[p].rgb != bg)) EXTEND_BOX(loA, hiA, p)
            if (any(imageB[p].rgb != bg)) EXTEND_BOX(loB, hiB, p)
        }
    }
    GroupMemoryBarrierWithGroupSync();
    int2 delta = loB - loA;
    if (any(loA > hiA) || any(loB > hiB) || all(delta == 0) ||
        any(hiB - hiA != delta) || any(hiA - loA < 1)) return;

    // Every texel must agree, including holes and multicolour interiors.
    for (int y1 = loA.y + local.y; y1 <= hiA.y; y1 += 16) {
        for (int x1 = loA.x + local.x; x1 <= hiA.x; x1 += 16) {
            int2 p = int2(x1,y1);
            if (any(imageA[p].rgb != imageB[p + delta].rgb)) InterlockedOr(invalid, 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (invalid) return;

    bool packed = (passValue & 8) != 0;
    int n = int(passValue & 7);
    // Restore an unchanged one-grid-cell rim around the sprite. Round the
    // same region to four pixels for both RGB and RGBA output layouts.
    int2 begin = max(first - 4, origin);
    int2 end = min(last + 4, origin + 127);
    begin.x &= ~3;
    end.x |= 3;
    end = min(end, int2(size)-1);
    if (any(begin > end) || any(begin < start) || any(end >= stop)) return;
    for (int k = 1; k < n; ++k) {
        // Bits 4..8 suppress writes to omitted output slots.
        if (passValue & (1u << (k + 3))) continue;
        int2 shift = int2(round(float2((n-k)*loA + k*loB) / n)) - loA;
        for (int yy = begin.y + local.y; yy <= end.y; yy += 16) {
            for (int xx = begin.x + local.x * (packed ? 4 : 1); xx <= end.x; xx += packed ? 64 : 16) {
                int2 p = int2(xx,yy);
                if (packed) {
                    float3 c[4];
                    [unroll] for (int t=0;t<4;++t) {
                        int2 q = p + int2(t,0);
                        c[t] = spritePixel(min(q,int2(size)-1),shift,loA,hiA,bg);
                    }
                    uint2 dst = uint2((xx/4)*3,yy);
                    putSprite(k,dst,float4(c[0],c[1].r));
                    if (xx+1 < int(size.x)) putSprite(k,dst+uint2(1,0),float4(c[1].gb,c[2].rg));
                    if (xx+2 < int(size.x)) putSprite(k,dst+uint2(2,0),float4(c[2].b,c[3]));
                } else putSprite(k,p,float4(spritePixel(p,shift,loA,hiA,bg),1));
            }
        }
    }
}
#undef EXTEND_BOX
#endif
