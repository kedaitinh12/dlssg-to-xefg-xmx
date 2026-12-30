#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
// Pure platform-independent policy, descriptor conversion, CBV packing,
// device gate, 128-slot upload ring, and state machine for W1d (D3D12 OpticalCompose).
// Built and tested on Linux with ASan/UBSan without Windows headers.

#include "../HudTierPolicy.h"
#include "../vulkan/VulkanPolicy.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace OpticalD3d12Policy
{
	inline constexpr uint32_t kDxgiFormatR10G10B10A2Unorm = 24u;
	inline constexpr uint32_t kOpticalD3d12RingSlots = 128u;
	inline constexpr uint32_t kOpticalD3d12NeverMatchedLimit = 300u;
	inline constexpr uint32_t kOpticalD3d12StatsInterval = 600u;
	inline constexpr uint32_t kOpticalD3d12CrashLatchClearCommits = 600u;
	inline constexpr uint32_t kOpticalD3d12ProbeMaxLinesPerContext = 8u;
	inline constexpr uint32_t kOpticalD3d12MinShaderModel = 0x64u; // D3D_SHADER_MODEL_6_4

	// D3D12_RESOURCE_STATES bit constants (matching d3d12.h)
	inline constexpr uint32_t kStateUnorderedAccess = 0x8u;
	inline constexpr uint32_t kStateNonPixelShaderResource = 0x40u;

	// Map DXGI format to shared VulkanPolicy OpticalResourceDesc::vkFormat. The formats that XeFG takes; all others -> 0.
	inline constexpr uint32_t DxgiToOpticalVkFormat(uint32_t dxgiFormat) noexcept
	{
		switch (dxgiFormat)
		{
		case kDxgiFormatR10G10B10A2Unorm: return VulkanPolicy::kOpticalVkFormatRgb10A2;
		case 28u: return VulkanPolicy::kOpticalVkFormatRgba8;     // DXGI_FORMAT_R8G8B8A8_UNORM
		case 29u: return VulkanPolicy::kOpticalVkFormatRgba8Srgb; // DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
		case 87u: return VulkanPolicy::kOpticalVkFormatBgra8;     // DXGI_FORMAT_B8G8R8A8_UNORM
		case 91u: return VulkanPolicy::kOpticalVkFormatBgra8Srgb; // DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
		default: return 0u;
		}
	}

	// XeFG's warps, and what the passes that take their place have to do differently for each. Delta-FG has the six of model 18 since
	// Build 70. The four of model 16 (its multi-frame network) take the optical flow from two buffers and tell the network where from.
	struct WarpKind
	{
		uint32_t program = 0;        // its number in the Vulkan model set. 0: not one of them
		uint32_t bytes = 0;          // of its DXIL
		const char* sha256 = "";     // and how the hash of that starts
		bool model16 = false;
		bool packed = false;         // an output with 8 bits of alpha: three images, the fourth one's colour in their alphas
		bool normalDepth = false;    // depth that isn't inverted
		bool fullMotion = false;     // motion vectors of the output's size: no depth, and nothing to search for
	};

	inline constexpr std::array<WarpKind, 10> kWarpKinds = {{
		{ 7423u, 42068u, "4d0dee8a" },
		{ 7417u, 42068u, "4008095b", false, false, true },
		{ 7444u, 41888u, "8c72d23e", false, true },
		{ 7420u, 41888u, "41fdd0aa", false, true, true },
		{ 7430u, 38888u, "64e48214", false, false, false, true },
		{ 7421u, 38704u, "43c0c713", false, true, false, true },
		{ 7472u, 49580u, "e6800a53", true },
		{ 7445u, 49580u, "8cb7e938", true, false, true },
		{ 7440u, 49372u, "8bde7db0", true, true },
		{ 7478u, 49372u, "f5326c8b", true, true, true },
	}};

	inline constexpr bool IsWarpSize(uint64_t bytes) noexcept
	{
		for (const auto& k : kWarpKinds)
			if (k.bytes == bytes)
				return true;
		return false;
	}

	inline constexpr WarpKind FindWarpKind(uint64_t bytes, std::string_view sha256) noexcept
	{
		for (const auto& k : kWarpKinds)
			if (k.bytes == bytes && sha256.substr(0, 8) == k.sha256)
				return k;
		return {};
	}

	inline constexpr WarpKind FindWarpKind(uint32_t program) noexcept
	{
		for (const auto& k : kWarpKinds)
			if (k.program == program)
				return k;
		return {};
	}

	// The warp's 51 root constants as model 18's has them, whose the passes of this mod take: model 16's has its last four in another
	// order. And the jitter is that warp's own business, one with vectors of the output's size doesn't use it either.
	inline void NormalizeWarpWords(const WarpKind& kind, const uint32_t w[51], uint32_t out[51]) noexcept
	{
		VulkanPolicy::OpticalWarpWords(w, kind.fullMotion, out, kind.model16);
	}

	using VulkanPolicy::FlowMapBytes;
	using VulkanPolicy::FlowMapGridAllowed;
	using VulkanPolicy::FlowMapGroups;

	// 256-byte (64-word) CBV for D12FlowMap, of the words of NormalizeWarpWords.
	inline void PackD3d12FlowMapCbv(const uint32_t w[51], uint32_t out64[64]) noexcept
	{
		std::memset(out64, 0, 64u * sizeof(uint32_t));
		VulkanPolicy::PackFlowMapConstants(w, out64);
	}

	// As VulkanPolicy's. flowFrame, the output's size, tells the compositions and Cleaner UI's passes that the flow is D12FlowMap's
	// (DeltaFlow.hlsli); the warp has a shader of its own.
	inline void PackFlowMapReader(const uint32_t w[51], uint32_t flowStep[4], uint32_t flowLast[4], uint32_t* flowFrame = nullptr) noexcept
	{
		VulkanPolicy::PackFlowMapReader(w, flowStep, flowLast);
		if (flowFrame)
		{
			flowFrame[0] = VulkanPolicy::OpticalFloatToUintBits(float(w[8]));
			flowFrame[1] = VulkanPolicy::OpticalFloatToUintBits(float(w[9]));
		}
	}

	// Spec §2.3: root UAV has no bounds check, and MotionMap writes 2x2 cells.
	// stride = (w[12] + 3) & ~1, rows = (w[13] + 3) & ~1.
	inline constexpr uint32_t OpticalMapStride(uint32_t mvW) noexcept
	{
		return (mvW + 3u) & ~1u;
	}

	inline constexpr uint32_t OpticalMapRows(uint32_t mvH) noexcept
	{
		return (mvH + 3u) & ~1u;
	}

	inline constexpr uint64_t OpticalMap0Bytes(uint32_t mvW, uint32_t mvH) noexcept
	{
		return static_cast<uint64_t>(OpticalMapStride(mvW)) * static_cast<uint64_t>(OpticalMapRows(mvH)) * 4ull;
	}

	inline constexpr uint64_t OpticalMap1Bytes(uint32_t mvW, uint32_t mvH) noexcept
	{
		return static_cast<uint64_t>(OpticalMapStride(mvW)) * static_cast<uint64_t>(OpticalMapRows(mvH)) * 8ull;
	}

	struct D3d12DescriptorInfo
	{
		uint64_t resource = 0;      // raw ID3D12Resource* pointer (comparison identity only, never dereferenced later)
		uint32_t viewFormat = 0;    // DXGI_FORMAT
		uint32_t viewDim = 0;       // 0=unknown, 1=buffer, 4=texture2d
		uint32_t mip = 0;
		uint32_t layer = 0;
		bool defaultMapping = true; // D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
		bool isUav = false;
		bool isBuffer = false;
		uint64_t firstElement = 0;
		uint64_t byteOffset = 0;
		uint64_t bytes = 0;
		uint64_t gpuVa = 0;         // buffer SRVs: where the view starts
		uint32_t width = 0;
		uint32_t height = 0;
		// Placed resource metadata (0 if committed or external)
		uint64_t heap = 0;
		uint64_t heapOffset = 0;
		uint64_t placedSize = 0;
		bool createdByProvider = false;
	};

	// Spec §3.3: convert D3D12 descriptor + placed-resource metadata to VulkanPolicy::OpticalResourceDesc.
	inline VulkanPolicy::OpticalResourceDesc ToOpticalResourceDesc(const D3d12DescriptorInfo& d) noexcept
	{
		VulkanPolicy::OpticalResourceDesc out{};
		if (d.resource == 0)
			return out;
		// Buffer views must start at firstElement == 0 to be valid for flow/t8.
		if (d.isBuffer && d.firstElement != 0)
			return out;

		out.handle = d.resource;
		out.heap = d.heap;
		out.heapOffset = d.heapOffset;
		out.memorySize = d.isBuffer ? d.bytes : d.placedSize;
		out.width = d.width;
		out.height = d.height;
		out.vkFormat = DxgiToOpticalVkFormat(d.viewFormat);
		out.viewType2d = (!d.isBuffer && d.viewDim == 4u);
		out.baseMip = d.mip;
		out.baseLayer = d.layer;
		out.defaultSwizzle = d.defaultMapping;
		out.external = !d.createdByProvider;
		out.isBuffer = d.isBuffer;
		return out;
	}

	// Spec §2.3 & §4.3: 256-byte (64-word) CBV for D12MotionMap.
	inline void PackD3d12MotionMapCbv(const uint32_t w[51], uint32_t out64[64]) noexcept
	{
		std::memset(out64, 0, 64u * sizeof(uint32_t));
		for (uint32_t i = 0; i < 51u; ++i)
			out64[i] = w[i];
		out64[60] = OpticalMapStride(w[12]);
		out64[61] = OpticalMapRows(w[13]);
	}

	// Spec §2.3 & §4.3: 256-byte (64-word) CBV for D12WarpMap / D12WarpMapHdr, and with model16 for D12WarpMap16 / D12WarpMap16Hdr.
	inline void PackD3d12WarpMapCbv(const uint32_t w[51], uint32_t out64[64], bool model16 = false) noexcept
	{
		std::memset(out64, 0, 64u * sizeof(uint32_t));
		VulkanPolicy::PackMapWarpConstants(w, out64);
		if (model16)
			PackFlowMapReader(w, out64 + 8, out64 + 12);
		out64[60] = OpticalMapStride(w[12]);
		out64[61] = OpticalMapRows(w[13]);
	}

	// Where both of those constant buffers have how the camera turned (DeltaTurn.hlsli): 0 leaves them as they are
	inline constexpr uint32_t kTurnAt = 56u;
	inline constexpr uint32_t kStillShadowsAt = 57u; // of Sharper motion's compositions
	inline constexpr uint32_t kSharperEdgeAt = 58u;  // of both

	// Spec §2.3 & §4.5 (and DX12 r2 §2.4): 256-byte (64-word) CBV for D12ComposeMap / D12ComposeQuads / D12SharpQuads.
	// Words 18..19 hold cols row stride (w[16] + 1) and rows (w[17]); words 62..63 hold tilesX/tilesY.
	inline void PackD3d12ComposeMapCbv(const uint32_t c[18], const uint32_t w[51], uint32_t out64[64], bool model16 = false) noexcept
	{
		std::memset(out64, 0, 64u * sizeof(uint32_t));
		VulkanPolicy::PackOpticalComposeMapConstants(c, w, out64);
		if (model16)
			PackFlowMapReader(w, out64 + 24, out64 + 28, out64 + 48);
		out64[18] = w[16] + 1u;
		out64[19] = w[17];
		out64[60] = OpticalMapStride(w[12]);
		out64[61] = OpticalMapRows(w[13]);
		out64[62] = (c[12] + 15u) / 16u;
		out64[63] = (c[13] + 15u) / 16u;
	}

	// Sharper motion from the splat that XeFG's warp has read, as nobody has touched it since: XeFG's own, the padded one, or model 16's.
	// All of them have a cell for each motion vector, x in the first plane and y in the second one. splat: the view that the warp had
	inline const char* CheckXefgSplat(const uint32_t w[51], const D3d12DescriptorInfo& splat, bool untouched) noexcept
	{
		if (!splat.isBuffer || splat.gpuVa == 0u || (splat.gpuVa & 3u) != 0u)
			return "splat_view";
		if (!untouched)
			return "splat_touched";
		if (w[16] == 0u || w[17] == 0u || w[16] != w[12] || w[17] != w[13])
			return "grid_scale";
		return splat.bytes >= static_cast<uint64_t>(w[16]) * w[17] * 8ull ? "ok" : "splat_size";
	}

	// Its rows aren't a cell longer. And with vectors of the output's size the shader wants the jitter, which is taken out of w for the rest
	inline void SetXefgSplat(const uint32_t w[51], const uint32_t jitter[2], uint32_t out64[64]) noexcept
	{
		out64[16] = jitter[0];
		out64[17] = jitter[1];
		out64[18] = w[16];
	}

	// Phụ lục r4: Tier 4 Cleaner UI buffer sizing helpers. After the lists, what DeltaHudBare.hlsl counts about the game's picture without
	// interface (HudBareWatch)
	inline constexpr uint64_t HudCountsAt(uint32_t tilesX, uint32_t tilesY) noexcept
	{
		return VulkanPolicy::DeltaHudListAt(VulkanPolicy::kHudLists) +
			(static_cast<uint64_t>(tilesX) * static_cast<uint64_t>(tilesY) * (VulkanPolicy::kHudLists + 1ull) + static_cast<uint64_t>(tilesX) * 2ull) * 4ull;
	}

	inline constexpr uint64_t HudListsBytes(uint32_t tilesX, uint32_t tilesY, bool drawn = true) noexcept
	{
		return HudCountsAt(tilesX, tilesY) + VulkanPolicy::DeltaHudBareBytes(tilesX, tilesY, drawn);
	}

	inline constexpr uint64_t HudMaskBytes(uint32_t outW, uint32_t outH) noexcept
	{
		const uint64_t mw = outW / 2u;
		const uint64_t mh = outH / 2u;
		return (mw > 0ull && mh > 0ull) ? (mw * mh * 4ull) : 256ull;
	}

	inline constexpr uint64_t HudWideBytes(uint32_t outW, uint32_t outH) noexcept
	{
		const uint64_t ww = (outW + 3u) / 4u;
		const uint64_t wh = (outH + 3u) / 4u;
		return (ww > 0ull && wh > 0ull) ? (ww * wh * 4ull) : 256ull;
	}

	inline constexpr uint64_t HudWaysBytes(uint32_t tilesX, uint32_t tilesY) noexcept
	{
		const uint64_t n = static_cast<uint64_t>(tilesX) * static_cast<uint64_t>(tilesY);
		return (n > 0ull) ? (n * 4ull) : 256ull;
	}

	inline constexpr uint64_t HudLayerBytes(uint32_t outW, uint32_t outH) noexcept
	{
		const uint64_t n = static_cast<uint64_t>(outW) * static_cast<uint64_t>(outH);
		return (n > 0ull) ? (n * 8ull) : 256ull;
	}

	// What the layer's pass knows of each pixel's scenes
	inline constexpr uint64_t HudScenesBytes(uint32_t outW, uint32_t outH) noexcept
	{
		const uint64_t n = static_cast<uint64_t>(outW) * static_cast<uint64_t>(outH);
		return (n > 0ull) ? (n * 4ull) : 256ull;
	}

	// Cleaner UI by the game's pictures without interface (DeltaHudApart.hlsli). For each 4 x 4 pixels a byte, and for each tile how far its
	// interface went, two of them with how sure each is
	inline constexpr uint64_t HudSmallBytes(uint32_t tilesX, uint32_t tilesY) noexcept { return HudWaysBytes(tilesX, tilesY) * 4ull; }
	inline constexpr uint64_t HudSwayBytes(uint32_t tilesX, uint32_t tilesY) noexcept { return HudWaysBytes(tilesX, tilesY) * 2ull; }

	// The pictures are copied to buffers, for no descriptor of XeFG's is of them: rows as CopyTextureRegion wants them
	inline constexpr uint32_t HudPicturePitch(uint32_t outW) noexcept { return (outW * 4u + 255u) & ~255u; }
	inline constexpr uint64_t HudPictureBytes(uint32_t outW, uint32_t outH) noexcept { return static_cast<uint64_t>(HudPicturePitch(outW)) * outH; }

	// How the kernels read a picture of this DXGI_FORMAT, typed or not. The bits count, as in the shown one: XeFG takes that as it is
	enum class HudPicture : uint32_t { Rgba8 = 0, Bgra8 = 1, Rgb10A2 = 2, None = ~0u };
	inline constexpr HudPicture HudPictureOf(uint32_t dxgi) noexcept
	{
		switch (dxgi)
		{
		case 23u: case 24u: return HudPicture::Rgb10A2;                                 // R10G10B10A2
		case 27u: case 28u: case 29u: return HudPicture::Rgba8;                         // R8G8B8A8
		case 87u: case 88u: case 90u: case 91u: case 92u: case 93u: return HudPicture::Bgra8; // B8G8R8A8, B8G8R8X8
		default: return HudPicture::None;
		}
	}
	// The shown ones are compared as their views give them, which would decode any other format
	inline constexpr bool HudShownFormat(uint32_t viewDxgi) noexcept
	{
		return viewDxgi == 28u || viewDxgi == 87u || viewDxgi == 24u; // R8G8B8A8_UNORM, B8G8R8A8_UNORM, R10G10B10A2_UNORM
	}
	// The format to name for the copy, typed: the kind and the size of the pixels are what has to be the same
	inline constexpr uint32_t HudPictureCopyFormat(uint32_t dxgi) noexcept
	{
		switch (dxgi)
		{
		case 23u: return 24u;
		case 27u: return 28u;
		case 90u: return 87u;
		case 92u: return 88u;
		default: return dxgi;
		}
	}

	// The stamp of the next pair, 1 to 255: 0 is what a fresh buffer has in every tile. It only goes on: starting over after a reset
	// would take the marks of a few pairs ago for this pair's.
	inline constexpr uint32_t NextHudStamp(uint32_t stamp) noexcept
	{
		return stamp % 255u + 1u;
	}

	// How many pairs of real frames what Cleaner UI has learnt outlives, if the ones in between weren't interpolated or not by its kernels:
	// it goes by the pixel of the screen (Delta-FG Build 78, DeltaMap::Remembered).
	inline constexpr uint32_t kHudPairsKept = 8u;

	// The number of the next pair. After a reset, such as a cut, nothing of before is known: one further than what is kept.
	inline constexpr uint32_t NextHudPair(uint32_t pair, bool reset) noexcept
	{
		return pair + (reset ? kHudPairsKept + 1u : 1u);
	}

	// Whether what an earlier pair left can be read: it has to be one of the last few, and with a layer of its own if this one has it.
	inline constexpr bool HudHistoryValid(uint32_t pair, uint32_t committedPair, bool committedLayer, bool useLayer) noexcept
	{
		return committedPair != 0u && pair > committedPair && pair - committedPair <= kHudPairsKept && (committedLayer || !useLayer);
	}

	// Cleaner UI where the game gives a picture without its interface: whether that picture is of use. It can be another frame's, or from before the
	// game's last effects, and then a good part of what moves isn't as in the shown one. It can have the interface as well, and then nothing differs.
	// The GPU counts that, and the counts get here some frames later. While nothing moves any picture looks right, so it's judged once a whole screen
	// has moved, and until it's known nothing goes by it. One that is of no use is looked at again now and then. One that lacks a part of the scene,
	// such as what is brightest, isn't tried again: there, what differs goes along with the scene, which most of an interface doesn't. Names, marks
	// and such do, so some of that is fine
	// (after TunedMap::BareWatch of xefg-FakeMichau-tuned-by-Valarck, GPL-3.0; tests/vulkan_runtime/optical_d3d12_test.cpp)
	// One whose colors something changed afterwards, as ReShade's effects or RenoDX do, differs in most of what moves. That change is learnt then
	// (HudlessColors.h) and the picture comes with it: that one is looked at from the start, and isn't used until it's known to be right
	// Another screen over the scene, as a menu, differs in all of it, and says nothing of a picture that is known to be of use (its commit 896d02c)
	class HudBareWatch
	{
	public:
		// Once for each pair of real frames that both have such a picture. counts: VulkanPolicy::kHudBareCounts, what the GPU counted since ever.
		// tiles: how many the output has. matched: this pair's pictures have the shown ones' colors, as they were learnt.
		// alone: there's no other way when it isn't of use, so one that is as the frame isn't turned down, and an interface is seen as soon as there
		// is any. pair: the number of it (NextHudPair), 0 where it isn't known. After a cut one that was turned down there is looked at anew, and one that
		// is being looked at goes on: in a scene with a cut every few pairs it would never be known. True if
		// what it says about the picture is another thing now, or if it turned it down once more
		bool Pair(const volatile uint32_t* counts, uint32_t tiles, bool matched = false, bool alone = false, uint32_t pair = 0u) noexcept
		{
			const uint32_t before = pair_;
			pair_ = pair;
			if (alone && !use_ && !look_ && pair != 0u && before != 0u && pair - before > kHudPairsKept)
			{
				const uint32_t refusals = refusals_;
				// Another scene, or the pictures weren't there for a while. What has been counted by now is of before that, and so are the pairs on their way
				*this = HudBareWatch{};
				last_ = Counts{ counts[0], counts[1], counts[2], counts[3], counts[10], counts[11] };
				pair_ = pair;
				alone_ = true;
				matched_ = look_ = matched;
				use_ = !matched;
				settles_ = true;
				refusals_ = refusals; // for the log, which has fewer and fewer of them
				return false;
			}
			alone_ = alone;
			if (starts_)
				last_ = Counts{ counts[0], counts[1], counts[2], counts[3], counts[10], counts[11] };
			starts_ = false;
			const Counts now{ counts[0], counts[1], counts[2], counts[3], counts[10], counts[11] };
			const bool used = use_, knew = known_, same = same_, held = holds_, was = rough_;
			refused_ = false;
			if (matched != matched_)
			{
				// Another picture. The pairs on their way were still with the one before, unless that was only looked at now and then
				matched_ = matched;
				settles_ = matched || use_;
				if (settles_ || alone)
					left_ = 0u;
				use_ = known_ = lacks_ = differs_ = same_ = holds_ = rough_ = false;
				bad_ = good_ = calm_ = held_ = much_ = 0u;
				strays_ = 0;
			}
			if (!settles_ && !use_ && !look_) // what has come since then is from before it was looked at
				last_ = now;
			const uint32_t pairs = now.pairs - last_.pairs, moved = now.moved - last_.moved;
			const bool enough = pairs >= kEnough && pairs < kRestarted && moved >= tiles;
			if (settles_)
			{
				if (pairs >= kEnough)
				{
					last_ = now;
					settles_ = false;
				}
			}
			else
			{
				if (enough && !lacks_)
					Judge(now, pairs, moved, tiles);
				if (enough || pairs >= kOld)
					last_ = now;
			}
			// Where there's no other way it's looked at once more right away, as it can have been a moment, and then after 4, 8, 16 and 32 pairs: each
			// look costs the GPU something. Nothing is cleaned by it any sooner for that
			if (!alone || known_)
				retry_ = 0u;
			else if (refused_ && !lacks_)
			{
				left_ = retry_;
				retry_ = retry_ == 0u ? 4u : retry_ * 2u < kFirstWait ? retry_ * 2u : kFirstWait;
			}
			look_ = !use_ && !lacks_ && (left_ == 0u || --left_ == 0u);
			refusals_ = refused_ ? refusals_ + 1u : use_ ? 0u : refusals_;
			return use_ != used || known_ != knew || same_ != same || holds_ != held || rough_ != was || refused_;
		}

		// The pictures come from somewhere else now, and the pairs on their way were still with the others
		void Restart() noexcept
		{
			*this = HudBareWatch{};
			settles_ = starts_ = true;
		}

		bool Use() const noexcept { return use_; }     // the pair goes by the picture, once it's known
		bool Look() const noexcept { return look_; }   // or it doesn't, and its picture is to be looked at
		bool Known() const noexcept { return known_; } // that it's of use
		bool Lacks() const noexcept { return lacks_; } // a part of the scene
		bool Same() const noexcept { return same_; }   // as the frame, and nothing goes by it until it isn't: no interface now, or it has it too
		// It's known to be of use, but nothing is alike now: another screen is over the scene. The passes clean nothing in such a pair, and go on with
		// the first one that is alike again
		bool Holds() const noexcept { return holds_; }
		// It's in use with the game's own colors, but more differs than an interface mostly does, as with a film grain over the shown one (v24)
		bool Rough() const noexcept { return rough_; }
		bool Refused() const noexcept { return refused_; } // looked at just now, and it isn't of use
		uint32_t Refusals() const noexcept { return refusals_; } // how often since it was the last time
		bool Matched() const noexcept { return matched_; } // it's the one with the learnt colors
		bool Differs() const noexcept { return differs_; } // in most of what moves, and not as another frame would: its colors may be other ones
		uint32_t Share() const noexcept { return share_; } // of what moved, what differs, in %
		uint32_t Late() const noexcept { return late_; }   // and of that, what is as in the frame before, or in the one after
		uint32_t Early() const noexcept { return early_; }
		uint32_t Along() const noexcept { return along_; } // of what moved, how much more differs and goes along with the scene than doesn't, in %

		// What the pair goes by, for the menu
		HudTier::CleanerUiBy By() const noexcept
		{
			using Is = HudTier::CleanerUiBy;
			if (holds_)
				return Is::HudlessHeld;
			if (use_ && known_)
				return matched_ ? Is::HudlessMatched : Is::Hudless;
			if (same_)
				return Is::HudlessSame;
			if (use_ || matched_)
				return matched_ ? Is::LookingMatched : Is::Looking;
			return lacks_ ? Is::HudlessLacks : !share_ ? Is::HudlessHasHud : late_ > 50u || early_ > 50u ? Is::HudlessOther : Is::HudlessWrong;
		}

		// The same where it's one that is made of the shown one's alpha
		HudTier::CleanerUiBy ByAlpha() const noexcept
		{
			using Is = HudTier::CleanerUiBy;
			return use_ && known_ ? Is::Alpha : use_ ? Is::AlphaLooking : Is::AlphaTurnedDown;
		}

	private:
		struct Counts { uint32_t differ = 0u, pairs = 0u, moved = 0u, along = 0u, late = 0u, early = 0u; };
		static constexpr uint32_t kEnough = 8u, kOld = 512u, kRestarted = 4096u; // pairs. With more than the last the counts are another buffer's
		static constexpr uint32_t kMostShare = 35u, kCalm = 4u, kLong = 16u, kFirstWait = 32u, kMostLooks = 64u, kMostWait = 1024u, kSettled = 1024u;
		static constexpr uint32_t kAlong = 9u; // a tile that goes along counts as this many that don't
		static constexpr uint32_t kHeld = 4096u; // pairs under another screen until the picture is looked at anew all the same
		static constexpr uint32_t kInterface = 12u, kRough = 32u; // of what moves, what an interface mostly makes differ, in %, and pairs with more

		void Judge(const Counts& now, uint32_t pairs, uint32_t moved, uint32_t tiles) noexcept
		{
			const uint32_t differ = now.differ - last_.differ, some = differ ? differ : 1u;
			// More than the few that are fine, and not all at once: a moment of it isn't enough to leave the picture for good. With learnt colors
			// it's what those are wrong about, so none of it is fine
			const int32_t along = int32_t(now.along - last_.along), fine = matched_ ? 0 : int32_t(moved / 4u), much = int32_t(tiles / 16u);
			strays_ = Within(strays_ + Within(along <= 0 ? along : along > fine ? along - fine : 0, -much, much / 4), -much, much);
			const bool withScene = strays_ >= much / 4 * 4;
			lacks_ = withScene && !matched_; // with learnt colors there may be some that haven't been learnt
			along_ = along > 0 ? uint32_t(uint64_t(along) * 100u / kAlong / moved) : 0u;
			share_ = uint32_t(uint64_t(differ) * 100u / moved);
			late_ = uint32_t(uint64_t(now.late - last_.late) * 100u / some);
			early_ = uint32_t(uint64_t(now.early - last_.early) * 100u / some);
			differs_ = share_ > kMostShare && late_ <= 50u && early_ <= 50u;
			// Nothing alike: a loading screen or a menu, which says nothing of the picture later on, or other colors. It isn't left out for long
			const bool another = share_ >= 90u && late_ <= 10u && early_ <= 10u;
			same_ = alone_ && !differ && !known_ && !lacks_;
			const bool fits = share_ <= kMostShare && (known_ || differ) && !withScene; // once it has had an interface, none now is fine
			// Where there's no other way to clean, what is known of the picture isn't thrown away for another screen, or closing a menu would take as
			// long as the first time
			const bool heldBefore = holds_;
			held_ = alone_ && known_ && use_ && another && !withScene ? held_ + pairs : 0u;
			holds_ = held_ != 0u && held_ <= kHeld;
			much_ = known_ && use_ && fits && !matched_ && share_ > kInterface ? much_ + pairs : 0u;
			rough_ = much_ >= kRough;
			if (lacks_)
			{
				use_ = known_ = false;
				refused_ = true;
			}
			else if (holds_ || (heldBefore && !fits)) // or that has just gone, in the middle of what was counted
				bad_ = 0u;
			else if (same_) // and right in all that moved, which leaves little to find out
			{
				use_ = true;
				bad_ = 0u;
				calm_ = calm_ > kCalm - 1u ? calm_ : kCalm - 1u;
			}
			else if (fits)
			{
				// Where the scene doesn't go far nothing tells whether all of it is there: then it's fine after a while
				calm_ += strays_ <= 0 ? 1u : 0u;
				known_ = known_ || strays_ == -much || calm_ >= kCalm;
				use_ = !matched_ || known_;
				bad_ = 0u;
				good_ += pairs;
				if (good_ >= kSettled)
					wait_ = kFirstWait;
			}
			else if (known_ && moved < uint64_t(pairs) * tiles / 10u)
			{
				// Hardly anything but the interface moves, which doesn't make it a bad one
			}
			else if (use_)
			{
				bad_ += pairs;
				use_ = known_ = known_ && bad_ < kLong; // a flash can be a moment
				calm_ = 0u;
				if (!use_)
				{
					left_ = wait_;
					if (!another)
						Longer();
					good_ = 0u;
					refused_ = true;
				}
			}
			else
			{
				if (!another && !matched_)
					Longer();
				else if (wait_ < kMostLooks)
					wait_ = wait_ * 2u < kMostLooks ? wait_ * 2u : kMostLooks;
				left_ = wait_;
				refused_ = true;
			}
			if (!differ && !use_ && !lacks_) // it has the interface as well, or there's none now: soon there may be
				left_ = wait_ = kFirstWait;
		}
		void Longer() noexcept { wait_ = wait_ * 2u < kMostWait ? wait_ * 2u : kMostWait; }
		static constexpr int32_t Within(int32_t v, int32_t least, int32_t most) noexcept { return v < least ? least : v > most ? most : v; }

		Counts last_{};
		bool use_ = true, look_ = false, known_ = false, lacks_ = false, refused_ = false, matched_ = false, differs_ = false, same_ = false, alone_ = false, holds_ = false, rough_ = false;
		bool settles_ = false; // the picture has been another one for a moment
		bool starts_ = false;  // and what has been counted by now is of the one before
		uint32_t share_ = 0u, late_ = 0u, early_ = 0u, along_ = 0u, bad_ = 0u, good_ = 0u, wait_ = kFirstWait, left_ = 0u, calm_ = 0u, held_ = 0u, much_ = 0u;
		uint32_t refusals_ = 0u, retry_ = 0u, pair_ = 0u;
		int32_t strays_ = 0;
	};

	// Between the watch, which finds that the game's picture without interface has other colors, and who learns how they change
	// (src/HudlessMatch.cpp). The composition's thread and the game's may be two
	class HudColorsLink
	{
	public:
		// The picture is the game's own. It has been asked for with the shown one's colors. It comes with them. It isn't right with them either
		enum class State : uint8_t { Own = 0, Asked, Matched, Refused };
		static constexpr uint32_t kUnseen = 8u; // that many times nothing differs: with the learnt colors it may have the interface in it
		// How many times more the picture with the learnt colors may turn out not to be right before they are thrown away. It starts at this once it has
		// been right, and another screen over the scene, as a menu, doesn't count
		static constexpr uint32_t kTrusted = 64u;
		static constexpr uint32_t kAnother = 90u; // of what moves, what differs, in %: another screen, as in HudBareWatch

		State Now() const noexcept { return state_.load(std::memory_order_acquire); }
		// After each HudBareWatch::Pair that returned true
		void Judged(const HudBareWatch& watch) noexcept
		{
			another_.store(watch.Share() >= kAnother, std::memory_order_release);
			rough_.store(watch.Rough(), std::memory_order_release);
			// The colors may have changed as well while nothing is alike, as when an effect is turned on
			if ((watch.Refused() || (watch.Holds() && !watch.Matched())) &&
				(watch.Matched() ? watch.Share() != 0u || watch.Refusals() >= kUnseen : watch.Differs()))
			{
				if (!watch.Matched())
					state_.store(State::Asked, std::memory_order_release);
				else if (!LookAgain(watch.Share() >= kAnother))
					state_.store(State::Refused, std::memory_order_release);
			}
			else if (watch.Use() && !watch.Matched())
				Change(State::Asked, State::Own); // it's right as it is, as after a loading screen
			if (watch.Matched() && watch.Known())
				trust_.store(watch.Holds() ? kTrusted - 1u : kTrusted, std::memory_order_release);
			if (watch.Use())
				failed_.store(false, std::memory_order_release);
		}
		// The learnt colors have been right, and aren't now: a menu is over the scene, or they have changed
		bool Rests() const noexcept
		{
			const uint32_t trust = trust_.load(std::memory_order_acquire);
			return trust != 0u && trust < kTrusted;
		}
		bool Another() const noexcept { return another_.load(std::memory_order_acquire); } // another screen is over the scene
		bool Rough() const noexcept { return rough_.load(std::memory_order_acquire); } // the game's own is in use, and learnt colors may be better

		// Both pictures of a pair have the learnt colors: from now on it's these that are looked at
		void MatchedPair() noexcept
		{
			if (!Change(State::Asked, State::Matched))
				Change(State::Own, State::Matched);
		}
		// The learning is over. failed: that wasn't it, and it's of no use to look for a while
		void Stopped(bool failed) noexcept
		{
			if (failed && !Rough()) // that one is of use as it is
			{
				failed_.store(true, std::memory_order_release);
				waits_.store(true, std::memory_order_release);
			}
			trust_.store(0u, std::memory_order_release);
			state_.store(State::Own, std::memory_order_release);
		}
		void TryAgain() noexcept { waits_.store(false, std::memory_order_release); }
		// The game gives the picture to nvngx itself, with the rest of what a frame is made from: then it's by it or not at all. The interface found
		// without it left ghosts around the character while the camera turned with none on the screen (Valarck's v16.1)
		void SetAlone(bool alone) noexcept { alone_.store(alone, std::memory_order_release); }
		bool Alone() const noexcept { return alone_.load(std::memory_order_acquire); }
		bool Waits() const noexcept { return waits_.load(std::memory_order_acquire); }
		bool Failed() const noexcept { return failed_.load(std::memory_order_acquire); } // it has been tried and the picture hasn't been right since
		void Reset() noexcept
		{
			state_.store(State::Own, std::memory_order_release);
			failed_.store(false, std::memory_order_release);
			waits_.store(false, std::memory_order_release);
			trust_.store(0u, std::memory_order_release);
			another_.store(false, std::memory_order_release);
			rough_.store(false, std::memory_order_release);
		}
		// Whether it's for Cleaner UI to say if the picture is of use, and not for whoever counts how many pixels differ, which with other colors
		// are most of them. by: what the watch says of it
		bool Judges(HudTier::CleanerUiBy by) const noexcept
		{
			using Is = HudTier::CleanerUiBy;
			const State now = Now();
			return now == State::Matched || now == State::Refused || (!Waits() && (now == State::Asked || by == Is::Looking || by == Is::HudlessWrong));
		}

	private:
		bool Change(State from, State to) noexcept { return state_.compare_exchange_strong(from, to, std::memory_order_acq_rel); }
		// Whether the picture with the learnt colors stays and is looked at once more, though it isn't right now
		bool LookAgain(bool another) noexcept
		{
			uint32_t trust = trust_.load(std::memory_order_acquire), left = 0u;
			do
			{
				if (trust == 0u)
					return false;
				left = another ? (trust < kTrusted ? trust : kTrusted - 1u) : trust - 1u;
			} while (!trust_.compare_exchange_weak(trust, left, std::memory_order_acq_rel));
			return true;
		}

		std::atomic<State> state_{ State::Own };
		std::atomic<bool> failed_{ false }, waits_{ false }, alone_{ false }, another_{ false }, rough_{ false };
		std::atomic<uint32_t> trust_{ 0u };
	};

	// Both real frames of a pair need such a picture. When one alone has it, because the option has just been turned on or the game left a frame out,
	// nothing is cleaned for a pair or two: finding the interface without it would hardly get anywhere in that time
	class HudBareWait
	{
	public:
		bool Wait(bool older, bool newer) noexcept // once per pair
		{
			waited_ = older == newer ? 0u : waited_ + 1u;
			return waited_ != 0u && waited_ <= 2u;
		}

	private:
		uint32_t waited_ = 0u;
	};

	// Phụ lục r4 (Build 71 #1): 256-byte (64-word) CBV for HUD warp-time passes (Mask/Grow/Near/Layer/Tiles).
	// Populates limit.xy (words 12..13) and tilesX/tilesY (words 62..63) from warp constants w[38], w[39],
	// NOT from compose constants (which do not exist yet at warp time).
	// word 10 (origin.z) carries useLayer (1 for F2 layer separation, 0 for F1 mask-only).
	// word 31 (flowLast.w) carries pairStamp = (stamp & 255) | (prevConsecutive ? 256 : 0).
	inline void PackD3d12HudWarpCbv(
		const uint32_t w[51],
		uint32_t pairStamp,
		bool useLayer,
		uint32_t out64[64],
		bool model16 = false) noexcept
	{
		std::memset(out64, 0, 64u * sizeof(uint32_t));
		out64[10] = useLayer ? 1u : 0u;
		out64[12] = w[38];
		out64[13] = w[39];
		out64[18] = w[16] + 1u;
		out64[19] = w[17];
		uint32_t mapWarp[32]{};
		VulkanPolicy::PackMapWarpConstants(w, mapWarp);
		for (uint32_t i = 0; i < 28u; ++i)
			out64[20u + i] = mapWarp[4u + i];
		if (model16)
			PackFlowMapReader(w, out64 + 24, out64 + 28, out64 + 48);
		out64[31] = pairStamp;
		out64[60] = OpticalMapStride(w[12]);
		out64[61] = OpticalMapRows(w[13]);
		out64[62] = (w[38] + 15u) / 16u;
		out64[63] = (w[39] + 15u) / 16u;
	}

	// How the pictures without interface lie, for the passes and the compositions that read them
	inline constexpr void SetHudPicture(uint32_t outW, HudPicture kind, uint32_t out64[64]) noexcept
	{
		out64[52] = HudPicturePitch(outW);
		out64[53] = static_cast<uint32_t>(kind);
	}

	// And what else the passes by them want to know, in the constants of PackD3d12HudWarpCbv. parity: which of the counts of two pairs are this
	// one's. byPicture: the interface that moves gets followed, first: it's the pair's first frame, which counts, known: the picture is of use
	inline constexpr void SetHudBare(uint32_t parity, bool byPicture, bool first, bool known, uint32_t pairStamp, uint32_t out64[64]) noexcept
	{
		out64[0] = 2u * parity;
		out64[1] = byPicture ? 1u | (first ? 2u : 0u) | (known ? 4u : 0u) : 0u;
		out64[31] = pairStamp;
	}

	// And the ones by the pictures that DeltaHudMade.hlsl makes, where the game gives none. They are known to be of use
	inline constexpr void SetHudMade(uint32_t outW, uint32_t parity, uint32_t out64[64]) noexcept
	{
		SetHudPicture(outW, HudPicture::Rgb10A2, out64);
		out64[0] = 2u * parity;
		out64[1] = 4u;
	}

	// DX12 r2 §4.2: 2D dispatch groups and 12-DWORD root constants for D12SplatClear (1024 B/group).
	inline void PackD3d12SplatClearConstants(
		uint64_t clearBytes,
		uint32_t& outGx,
		uint32_t& outGy,
		uint32_t out12[12]) noexcept
	{
		std::memset(out12, 0, 12u * sizeof(uint32_t));
		if (clearBytes == 0ull)
		{
			outGx = 0u;
			outGy = 0u;
			return;
		}
		const uint64_t totalGroups = (clearBytes + 1023ull) / 1024ull;
		const uint32_t gx = (totalGroups > 32768ull) ? 32768u : static_cast<uint32_t>(totalGroups);
		const uint32_t gy = static_cast<uint32_t>((totalGroups + gx - 1ull) / gx);
		outGx = gx;
		outGy = gy;
		out12[0] = static_cast<uint32_t>(clearBytes);
		out12[1] = gx;
	}

	struct RootConstWordTracker
	{
		static constexpr uint32_t kMaxWords = 64u;
		std::array<uint32_t, kMaxWords> words{};
		uint64_t validMask = 0ull;

		void Clear() noexcept { words.fill(0u); validMask = 0ull; }

		void SetConstant(uint32_t val, uint32_t offset) noexcept
		{
			if (offset >= kMaxWords) return;
			words[offset] = val;
			validMask |= (1ull << offset);
		}

		void SetConstants(uint32_t count, const uint32_t* src, uint32_t offset) noexcept
		{
			if (!src || count == 0u) return;
			for (uint32_t i = 0; i < count; ++i)
			{
				const uint32_t pos = offset + i;
				if (pos < kMaxWords)
				{
					words[pos] = src[i];
					validMask |= (1ull << pos);
				}
			}
		}

		bool HasAllWords(uint32_t count) const noexcept
		{
			if (count == 0u || count > kMaxWords) return false;
			const uint64_t need = (count == 64u) ? ~0ull : ((1ull << count) - 1ull);
			return (validMask & need) == need;
		}
	};

	// Spec §5: Device gate in exact priority order.
	struct OpticalD3d12GateInputs
	{
		int envOverride = -1; // -1 unset, 0 off, 1 on (overrides ini only, never bypasses checks)
		bool iniEnabled = false;
		bool isVulkanRoute = false;
		uint32_t shaderModel = 0; // e.g. 0x64 for SM 6.4
		uint32_t waveLaneMin = 0;
		uint32_t waveLaneMax = 0;
		bool crashLatched = false;
		bool programsValid = false;
		bool dispatchDumpEnabled = false;
		bool d3d12OpticalVerified = false;
	};

	struct OpticalD3d12GateDecision
	{
		bool enabled = false;
		const char* reason = "unknown";
	};

	// Whether the crash latch of something that has been in frames, and isn't any more, can go until it is again: a driver that one of them
	// had hung takes no more frames. It would stay armed for the rest of the session in a game that has it in its menus alone
	inline constexpr uint64_t kOpticalD3d12LatchIdleExecutes = 120u;
	inline constexpr bool CrashLatchIdle(bool armed, bool cleared, bool compiling, uint64_t commits, uint64_t execute, uint64_t lastCommit) noexcept
	{
		return armed && !cleared && !compiling && commits != 0u && execute > lastCommit + kOpticalD3d12LatchIdleExecutes;
	}

	struct CleanerUiGateInputs
	{
		bool opticalEnabled = false;
		bool opticalActive = false;
		bool opticalCommitting = true; // the composition of ours went in lately
		bool quads = true;             // and it was the one by quads, the only one with Cleaner UI
		bool oddSize = false;          // of the output: the mask would end before it
		bool crashLatched = false;
		bool f1ProgramsValid = false;
		bool f2ProgramsValid = false;
		bool compiling = false;
		bool measureSuspended = false;
		bool forceDisableForMeasure = false;
		bool layerRequested = true;
	};

	struct CleanerUiGateDecision
	{
		bool usable = false;       // independent of M1 suspend flag (Spec §7.1)
		bool active = false;       // usable && !measureSuspended && !forceDisableForMeasure
		bool layerUsable = false;
		const char* reason = "off";
	};

	inline CleanerUiGateDecision EvaluateCleanerUiGate(const CleanerUiGateInputs& in) noexcept
	{
		if (!in.opticalEnabled)
			return {false, false, false, "optical_off"};
		if (in.crashLatched)
			return {false, false, false, "latched"};
		if (!in.f1ProgramsValid)
			return {false, false, false, "no_program"};
		if (in.compiling)
			return {false, false, false, "compiling"};
		if (!in.opticalActive)
			return {false, false, false, "optical_inactive"};
		if (!in.opticalCommitting)
			return {false, false, false, "no_optical_commit"};
		if (in.oddSize)
			return {false, false, false, "odd_size"};
		if (!in.quads)
			return {false, false, false, "not_quads"};
		const bool layerOk = in.layerRequested && in.f2ProgramsValid;
		const bool active = !in.measureSuspended && !in.forceDisableForMeasure;
		return {true, active, layerOk, active ? "ok" : "measure_suspended"};
	}

	// DX-W: the compositions of Sharper motion and Cleaner UI in waves of 32. The driver chooses the size of the others, and on RDNA 2
	// that may be 64: in Delta-FG's tests 32 is faster there on Vulkan. Nobody has measured it on DX12 or on RDNA 3 and 4.
	struct ComposeWave32Inputs
	{
		int envOverride = -1; // XEFG_COMPOSE_WAVE32
		bool iniEnabled = false;
		bool isRdna2 = false;
		uint32_t shaderModel = 0; // [WaveSize] takes 6.6
		bool waveOps = false;
		uint32_t waveLaneMin = 0;
		uint32_t waveLaneMax = 0;
		bool programsValid = false; // any of the four
	};

	inline OpticalD3d12GateDecision EvaluateComposeWave32Gate(const ComposeWave32Inputs& in) noexcept
	{
		if (in.envOverride == 0 || (in.envOverride < 0 && !in.iniEnabled))
			return {false, "disabled"};
		if (!in.isRdna2)
			return {false, "not_rdna2"};
		if (in.shaderModel < 0x66u)
			return {false, "no_sm66"};
		if (!in.waveOps || in.waveLaneMin > 32u || in.waveLaneMax < 32u)
			return {false, "no_wave32"};
		if (!in.programsValid)
			return {false, "no_program"};
		return {true, "ok"};
	}

	inline OpticalD3d12GateDecision EvaluateOpticalD3d12Gate(const OpticalD3d12GateInputs& in) noexcept
	{
		if (in.envOverride == 0)
			return {false, "env_off"};
		if (in.envOverride < 0 && !in.iniEnabled)
			return {false, "off_in_menu"};
		if (in.isVulkanRoute)
			return {false, "vulkan_route"};
		if (in.shaderModel < kOpticalD3d12MinShaderModel)
			return {false, "sm"};
		if (!(in.waveLaneMin <= 32u && 32u <= in.waveLaneMax))
			return {false, "wave"};
		if (in.crashLatched)
			return {false, "latched"};
		if (!in.programsValid)
			return {false, "no_program"};
		if (in.dispatchDumpEnabled)
			return {false, "dispatch_dump"};
		return {true, in.d3d12OpticalVerified ? "ok" : "on_unverified"};
	}

	struct DispatchArgs
	{
		uint32_t x = 0;
		uint32_t y = 0;
		uint32_t z = 0;
		bool IsZero() const noexcept { return x == 0u && y == 0u && z == 0u; }
		bool operator==(const DispatchArgs& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
		bool operator!=(const DispatchArgs& o) const noexcept { return !(*this == o); }
	};

	// DX12 r2 §3.1: 12 dispatch triplets (144 bytes) per ring slot in exact order.
	enum class SlotTriplet : uint32_t
	{
		ClearStock = 0,
		ClearCols = 1,
		SplatStock = 2,
		SplatCols = 3,
		Map = 4,
		Mask = 5,
		Grow = 6,
		WarpNew = 7,
		Near = 8,
		Tiles = 9,
		WarpOld = 10,
		Made = 11, // the whole frame that DeltaHudMade.hlsl starts from
		Count = 12,
	};

	inline constexpr uint32_t kSlotTripletCount = static_cast<uint32_t>(SlotTriplet::Count);
	inline constexpr uint32_t kSlotArgsBytes = kSlotTripletCount * 12u; // 144 bytes

	inline constexpr uint32_t SlotTripletByteOffset(SlotTriplet t) noexcept
	{
		return static_cast<uint32_t>(t) * 12u;
	}

	struct SlotState
	{
		DispatchArgs clearStock{};
		DispatchArgs clearCols{};
		DispatchArgs splatStock{};
		DispatchArgs splatCols{};
		DispatchArgs map{};
		DispatchArgs mask{};
		DispatchArgs grow{};
		DispatchArgs warpNew{};
		DispatchArgs nearTiles{}; // not "near": windows.h defines that name away
		DispatchArgs tiles{};
		DispatchArgs warpOld{};
		DispatchArgs made{};
		bool bothMode = false;
		bool inUse = false;
		bool pendingFence = false;
		uint64_t retireFence = 0;
	};

	// Spec §4.2 & DX12 r2 §3.1: 128-slot ring, 12 triplets (144 B) per slot, reused oldest first.
	class SlotRing
	{
	public:
		static constexpr uint32_t kSlots = kOpticalD3d12RingSlots;

		void Reset() noexcept
		{
			for (auto& s : slots_) s = {};
			cursor_ = 0u;
		}

		bool Acquire(uint64_t completedFence, uint32_t& outSlot) noexcept
		{
			for (uint32_t i = 0; i < kSlots; ++i)
			{
				const uint32_t idx = (cursor_ + i) % kSlots;
				auto& s = slots_[idx];
				const bool freeNow = !s.inUse || (!s.pendingFence && s.retireFence <= completedFence);
				if (freeNow)
				{
					s = {};
					s.inUse = true;
					s.pendingFence = true;
					s.retireFence = 0;
					cursor_ = (idx + 1u) % kSlots;
					outSlot = idx;
					return true;
				}
			}
			return false;
		}

		void WriteClearInitial(uint32_t idx, DispatchArgs clearStockArgs) noexcept
		{
			if (idx >= kSlots) return;
			slots_[idx].clearStock = clearStockArgs;
			slots_[idx].clearCols = {0u, 0u, 0u};
		}

		void WriteSplatInitial(uint32_t idx, DispatchArgs splatStockArgs) noexcept
		{
			if (idx >= kSlots) return;
			slots_[idx].splatStock = splatStockArgs;
			slots_[idx].splatCols = {0u, 0u, 0u};
		}

		void CommitColumns(uint32_t idx, DispatchArgs clearColsArgs, DispatchArgs splatColsArgs) noexcept
		{
			if (idx >= kSlots) return;
			slots_[idx].clearStock = {0u, 0u, 0u};
			slots_[idx].clearCols = clearColsArgs;
			slots_[idx].splatStock = {0u, 0u, 0u};
			slots_[idx].splatCols = splatColsArgs;
			slots_[idx].bothMode = false;
		}

		void SetColumnsBoth(
			uint32_t idx,
			DispatchArgs clearStockArgs,
			DispatchArgs clearColsArgs,
			DispatchArgs splatStockArgs,
			DispatchArgs splatColsArgs) noexcept
		{
			if (idx >= kSlots) return;
			slots_[idx].clearStock = clearStockArgs;
			slots_[idx].clearCols = clearColsArgs;
			slots_[idx].splatStock = splatStockArgs;
			slots_[idx].splatCols = splatColsArgs;
			slots_[idx].bothMode = true;
		}

		void WriteInitial(uint32_t idx, DispatchArgs oldArgs) noexcept
		{
			if (idx >= kSlots) return;
			slots_[idx].map = {0u, 0u, 0u};
			slots_[idx].mask = {0u, 0u, 0u};
			slots_[idx].grow = {0u, 0u, 0u};
			slots_[idx].warpNew = {0u, 0u, 0u};
			slots_[idx].nearTiles = {0u, 0u, 0u};
			slots_[idx].tiles = {0u, 0u, 0u};
			slots_[idx].made = {0u, 0u, 0u};
			slots_[idx].warpOld = oldArgs;
		}

		void CommitNew(uint32_t idx, DispatchArgs mapArgs, DispatchArgs warpNewArgs) noexcept
		{
			if (idx >= kSlots) return;
			slots_[idx].map = mapArgs;
			slots_[idx].warpNew = warpNewArgs;
			slots_[idx].warpOld = {0u, 0u, 0u};
		}

		void CommitHud(
			uint32_t idx,
			DispatchArgs maskArgs,
			DispatchArgs growArgs,
			DispatchArgs nearArgs,
			DispatchArgs tilesArgs,
			DispatchArgs madeArgs = {}) noexcept
		{
			if (idx >= kSlots) return;
			slots_[idx].made = madeArgs;
			slots_[idx].mask = maskArgs;
			slots_[idx].grow = growArgs;
			slots_[idx].nearTiles = nearArgs;
			slots_[idx].tiles = tilesArgs;
		}

		void AssignFenceToPending(uint64_t signalFence) noexcept
		{
			for (auto& s : slots_)
			{
				if (s.inUse && s.pendingFence)
				{
					s.pendingFence = false;
					s.retireFence = signalFence;
				}
			}
		}

		const SlotState& Slot(uint32_t idx) const noexcept { return slots_[idx]; }

		// DX12 r2 §3.1 invariant: for every recorded stock/new pair, exactly one side is non-zero
		// (except when bothMode is set per §3.3), and recorded groups stay on the same side.
		bool SlotHasValidForm(uint32_t idx) const noexcept
		{
			const auto& s = slots_[idx];
			if (!s.inUse) return true;

			const bool hasClear = !s.clearStock.IsZero() || !s.clearCols.IsZero();
			const bool hasSplat = !s.splatStock.IsZero() || !s.splatCols.IsZero();
			const bool hasWarp = !s.warpOld.IsZero() || !s.map.IsZero() || !s.warpNew.IsZero();
			if (!hasClear && !hasSplat && !hasWarp)
				return false;

			if (hasClear)
			{
				const bool bothClear = !s.clearStock.IsZero() && !s.clearCols.IsZero();
				if (bothClear && !s.bothMode) return false;
			}
			if (hasSplat)
			{
				const bool bothSplat = !s.splatStock.IsZero() && !s.splatCols.IsZero();
				if (bothSplat && !s.bothMode) return false;
			}
			if (hasWarp)
			{
				const bool oldWarp = !s.warpOld.IsZero() && s.map.IsZero() && s.warpNew.IsZero();
				const bool newWarp = s.warpOld.IsZero() && !s.map.IsZero() && !s.warpNew.IsZero();
				if (!oldWarp && !newWarp) return false;
			}

			if (!s.bothMode)
			{
				if (hasClear && hasSplat)
				{
					const bool clearNew = !s.clearCols.IsZero();
					const bool splatNew = !s.splatCols.IsZero();
					if (clearNew != splatNew) return false;
				}
				if (hasSplat && !s.splatCols.IsZero())
				{
					// Column splat committed without warp committed to new side is invalid.
					if (!hasWarp || !s.warpOld.IsZero() || s.map.IsZero())
						return false;
				}
			}
			return true;
		}

	private:
		std::array<SlotState, kSlots> slots_{};
		uint32_t cursor_ = 0u;
	};

	enum class WindowState : uint8_t
	{
		Idle = 0,
		Armed = 1,
	};

	struct WarpAction
	{
		bool emitIndirect = false;
		uint32_t slot = 0;
		bool hdr = false;
		DispatchArgs mapArgs{};
		DispatchArgs warpNewArgs{};
		DispatchArgs warpOldArgs{};
		const char* skipReason = "ok";
	};

	struct ComposeAction
	{
		bool emitNewCompose = false;
		bool useQuads = false;
		bool addsInterface = false; // not by quads, but Sharper motion's version for it can take it, with quadArgs
		uint32_t slot = 0;
		DispatchArgs composeArgs{}, quadArgs{};
		const char* skipReason = "ok";
	};

	// Pure state machine for W1d (Spec §4.3–§4.6), testable in isolation on Linux with 100k fuzz sequences.
	class OpticalD3d12StateMachine
	{
	public:
		void ResetAll() noexcept
		{
			ring_.Reset();
			stale_.ClearAll();
			state_ = WindowState::Idle;
			activeSlot_ = 0;
			inExecute_ = false;
			suspendedThisExec_ = false;
			newComposeDispatchedThisExec_ = false;
			contextDisabled_ = false;
			sessionDisabled_ = false;
			neverMatched_ = false;
			warpCount_ = 0;
			committedCount_ = 0;
			abandonedCount_ = 0;
			quadsCount_ = 0;
			hdrCount_ = 0;
			lastReason_ = "none";
		}

		void BeginExecute(bool suspended, uint64_t initialHeap) noexcept
		{
			inExecute_ = true;
			suspendedThisExec_ = suspended;
			newComposeDispatchedThisExec_ = false;
			state_ = WindowState::Idle;
			boundHeap_ = initialHeap;
			writtenCount_ = 0;
		}

		// Another XeFG context (or the same one made again): what turned the last one off says nothing about it.
		void OnContextChanged() noexcept { contextDisabled_ = false; }

		WarpAction OnWarp(
			const VulkanPolicy::OpticalWarpInputs& warpIn,
			const VulkanPolicy::OpticalMotionMapInputs& mapIn,
			uint64_t completedFence,
			bool compiling,
			bool sourceAliased,
			uint32_t preAcquiredSlot = ~0u) noexcept
		{
			WarpAction act{};
			if (!inExecute_)
			{
				act.skipReason = "not_in_execute";
				return act;
			}
			if (sessionDisabled_)
			{
				act.skipReason = lastReason_;
				return act;
			}
			if (contextDisabled_)
			{
				act.skipReason = lastReason_;
				return act;
			}
			if (neverMatched_)
			{
				act.skipReason = "never_matched";
				return act;
			}
			if (suspendedThisExec_)
			{
				act.skipReason = "measure_suspended";
				return act;
			}
			if (compiling)
			{
				act.skipReason = "compiling";
				return act;
			}

			++warpCount_;

			// Spec §4.4: a second warp while armed abandons the armed window and runs stock.
			if (state_ == WindowState::Armed)
			{
				Abandon("second_warp");
				act.skipReason = "second_warp";
				return act;
			}

			const auto wRes = VulkanPolicy::CheckOpticalWarp(warpIn);
			if (!wRes.ok)
			{
				lastReason_ = wRes.reason;
				act.skipReason = wRes.reason;
				return act;
			}
			const auto mRes = VulkanPolicy::CheckMotionMap(mapIn);
			if (!mRes.ok)
			{
				lastReason_ = mRes.reason;
				act.skipReason = mRes.reason;
				return act;
			}
			if (sourceAliased)
			{
				contextDisabled_ = true;
				lastReason_ = "source_aliased";
				act.skipReason = "source_aliased";
				return act;
			}

			uint32_t slot = preAcquiredSlot;
			if (slot >= SlotRing::kSlots)
			{
				if (!ring_.Acquire(completedFence, slot))
				{
					lastReason_ = "ring_full";
					act.skipReason = "ring_full";
					return act;
				}
			}

			uint32_t mapGx = 0, mapGy = 0;
			VulkanPolicy::OpticalMotionMapGroups(warpIn.w[12], warpIn.w[13], mapGx, mapGy);
			const DispatchArgs mapArgs{mapGx, mapGy, 1u};
			const DispatchArgs warpNewArgs{warpIn.x, warpIn.y, warpIn.z};
			const DispatchArgs warpOldArgs{warpIn.x, warpIn.y, warpIn.z};

			// Spec §4.2: write all 36 bytes immediately (old = real, new = 0).
			ring_.WriteInitial(slot, warpOldArgs);

			state_ = WindowState::Armed;
			activeSlot_ = slot;
			armedMapArgs_ = mapArgs;
			armedWarpNewArgs_ = warpNewArgs;
			armedHdr_ = (warpIn.w[48] == 1u);
			heapAtWarp_ = boundHeap_;
			writtenCount_ = 0;
			flowRes_ = warpIn.flowCopied ? 0u : warpIn.flow.handle;
			frameARes_ = warpIn.frameA.handle;
			frameBRes_ = warpIn.frameB.handle;
			motionRes_ = mapIn.motion.handle;
			noiseRes_ = mapIn.noise.handle;
			for (int i = 0; i < 4; ++i)
			{
				u1to4_[i] = warpIn.u[i].handle;
				// Note: warpOld is initially active; u1..u4 only become stale when CommitAfterNewComposeDispatch runs.
			}

			act.emitIndirect = true;
			act.slot = slot;
			act.hdr = armedHdr_;
			act.mapArgs = mapArgs;
			act.warpNewArgs = warpNewArgs;
			act.warpOldArgs = warpOldArgs;
			act.skipReason = "ok";
			return act;
		}

		void OnSetDescriptorHeap(uint64_t heap) noexcept
		{
			boundHeap_ = heap;
		}

		void OnBarrierTransition(uint64_t resource, uint32_t stateBefore, uint32_t stateAfter, bool isInternal) noexcept
		{
			if (isInternal)
				return;

			// Stale tracker: any write (transition to UAV) clears stale mark for that warp image.
			if ((stateAfter & kStateUnorderedAccess) != 0u)
				stale_.ClearOnWrite(resource);

			if (state_ != WindowState::Armed)
				return;

			// Spec §4.5: remember what was written and made readable since the warp.
			if ((stateBefore & kStateUnorderedAccess) != 0u && (stateAfter & kStateNonPixelShaderResource) != 0u)
			{
				if (!IsWarpImage(resource) && writtenCount_ < written_.size())
					written_[writtenCount_++] = resource;
			}

			// Spec §4.4: source resource transitioned to non-SRV state -> abandon.
			if (IsSourceResource(resource) && (stateAfter & kStateNonPixelShaderResource) == 0u)
			{
				Abandon("source_transition");
				return;
			}

			// Spec §4.4: u1..u4 transitioned back to UAV -> abandon.
			if (IsWarpImage(resource) && (stateAfter & kStateUnorderedAccess) != 0u)
			{
				Abandon("warp_image_written");
				return;
			}
		}

		void OnBarrierUav(uint64_t resource, bool isInternal) noexcept
		{
			if (isInternal || state_ != WindowState::Armed)
				return;
			// A null UAV barrier only orders UAV work. Writing a source would need a transition out of its read state.
			if (IsSourceResource(resource))
				Abandon("source_written");
		}

		void OnBarrierAliasing(bool isInternal) noexcept
		{
			if (isInternal || state_ != WindowState::Armed)
				return;
			Abandon("aliasing");
		}

		void OnResetOrClearOrBundle() noexcept
		{
			if (state_ == WindowState::Armed)
				Abandon("list_reset");
		}

		// t0: the network's output that the composition reads. It must have been written between the two passes.
		ComposeAction OnCompose(const VulkanPolicy::OpticalComposeInputs& compIn, uint64_t t0) noexcept
		{
			ComposeAction act{};
			if (state_ != WindowState::Armed)
			{
				// Spec §4.6: stock composition reading stale u1..u4 without a prior old warp -> disable session.
				for (int i = 0; i < 4; ++i)
				{
					if (stale_.IsStale(compIn.compT[i].handle))
					{
						sessionDisabled_ = true;
						lastReason_ = "stale_read";
						act.skipReason = "stale_read";
						return act;
					}
				}
				act.skipReason = "not_armed";
				return act;
			}

			if (boundHeap_ != heapAtWarp_)
			{
				Abandon("heap_changed");
				act.skipReason = "heap_changed";
				return act;
			}

			VulkanPolicy::OpticalComposeInputs checked = compIn;
			checked.t0WrittenInWindow = WrittenInWindow(t0);
			const auto cRes = VulkanPolicy::CheckOpticalComposition(checked);
			if (!cRes.ok)
			{
				Abandon("no_match");
				act.skipReason = cRes.reason;
				return act;
			}

			const bool useQuads = VulkanPolicy::OpticalComposeQuadAllowed(
				compIn.c[14], compIn.c[15], compIn.warpW, compIn.warpH, /*anySize=*/true);
			uint32_t qx = 0, qy = 0;
			VulkanPolicy::OpticalComposeQuadGroups(compIn.x, compIn.y, qx, qy);

			act.emitNewCompose = true;
			act.useQuads = useQuads;
			act.addsInterface = VulkanPolicy::OpticalComposeAddsInterface(compIn.c[14], compIn.c[15], compIn.warpW, compIn.warpH, /*anySize=*/true);
			act.slot = activeSlot_;
			act.quadArgs = {qx, qy, 1u};
			act.composeArgs = useQuads ? act.quadArgs : DispatchArgs{compIn.x, compIn.y, compIn.z};
			act.skipReason = "ok";
			return act;
		}

		// Spec §4.5: MUST be called ONLY AFTER the new composition dispatch has been emitted!
		void CommitAfterNewComposeDispatch(bool usedQuads) noexcept
		{
			if (state_ != WindowState::Armed)
				return;
			newComposeDispatchedThisExec_ = true;
			// Commit slot: map = real, warpNew = real, warpOld = (0,0,0).
			ring_.CommitNew(activeSlot_, armedMapArgs_, armedWarpNewArgs_);
			stale_.MarkStale(u1to4_);
			++committedCount_;
			if (usedQuads) ++quadsCount_;
			if (armedHdr_) ++hdrCount_;
			lastReason_ = "ok";
			state_ = WindowState::Idle;
		}

		// Called if emitting the new composition failed before dispatch (leaves warpOld active).
		void AbortComposeBeforeCommit(const char* reason) noexcept
		{
			if (state_ == WindowState::Armed)
				Abandon(reason ? reason : "compose_error");
		}

		void EndExecute(uint64_t signalFence) noexcept
		{
			if (state_ == WindowState::Armed)
				Abandon("no_composition");
			ring_.AssignFenceToPending(signalFence);
			inExecute_ = false;
			if (!neverMatched_ && warpCount_ >= kOpticalD3d12NeverMatchedLimit && committedCount_ == 0u)
			{
				neverMatched_ = true;
				lastReason_ = "never_matched";
			}
		}

		WindowState State() const noexcept { return state_; }
		bool NewComposeDispatchedThisExec() const noexcept { return newComposeDispatchedThisExec_; }
		bool IsSessionDisabled() const noexcept { return sessionDisabled_; }
		bool IsContextDisabled() const noexcept { return contextDisabled_; }
		bool IsNeverMatched() const noexcept { return neverMatched_; }
		uint64_t WarpCount() const noexcept { return warpCount_; }
		uint64_t CommittedCount() const noexcept { return committedCount_; }
		uint64_t AbandonedCount() const noexcept { return abandonedCount_; }
		uint64_t QuadsCount() const noexcept { return quadsCount_; }
		uint64_t HdrCount() const noexcept { return hdrCount_; }
		const char* LastReason() const noexcept { return lastReason_; }
		const SlotRing& Ring() const noexcept { return ring_; }
		SlotRing& MutableRing() noexcept { return ring_; }

	private:
		bool IsSourceResource(uint64_t r) const noexcept
		{
			return r != 0 && (r == flowRes_ || r == frameARes_ || r == frameBRes_ || r == motionRes_ || r == noiseRes_);
		}

		bool WrittenInWindow(uint64_t r) const noexcept
		{
			for (uint32_t i = 0; r != 0 && i < writtenCount_; ++i)
				if (written_[i] == r)
					return true;
			return false;
		}

		bool IsWarpImage(uint64_t r) const noexcept
		{
			return r != 0 && (r == u1to4_[0] || r == u1to4_[1] || r == u1to4_[2] || r == u1to4_[3]);
		}

		void Abandon(const char* reason) noexcept
		{
			state_ = WindowState::Idle;
			++abandonedCount_;
			lastReason_ = reason;
		}

		SlotRing ring_{};
		VulkanPolicy::OpticalStaleTracker stale_{};
		WindowState state_ = WindowState::Idle;
		uint32_t activeSlot_ = 0;
		DispatchArgs armedMapArgs_{};
		DispatchArgs armedWarpNewArgs_{};
		bool armedHdr_ = false;
		uint64_t boundHeap_ = 0;
		uint64_t heapAtWarp_ = 0;
		std::array<uint64_t, 128> written_{}; // resources that went from UAV to readable since the warp
		uint32_t writtenCount_ = 0;
		uint64_t flowRes_ = 0, frameARes_ = 0, frameBRes_ = 0, motionRes_ = 0, noiseRes_ = 0;
		uint64_t u1to4_[4]{};
		bool inExecute_ = false;
		bool suspendedThisExec_ = false;
		bool newComposeDispatchedThisExec_ = false;
		bool contextDisabled_ = false;
		bool sessionDisabled_ = false;
		bool neverMatched_ = false;
		uint64_t warpCount_ = 0;
		uint64_t committedCount_ = 0;
		uint64_t abandonedCount_ = 0;
		uint64_t quadsCount_ = 0;
		uint64_t hdrCount_ = 0;
		const char* lastReason_ = "none";
	};

} // namespace OpticalD3d12Policy
