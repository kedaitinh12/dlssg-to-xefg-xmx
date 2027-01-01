#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace MvEdgeFixPolicy
{
	enum class Mode : uint32_t
	{
		Off = 0u,
		EdgeOnly = 1u,      // Keep original MV per texel; run only the 2-texel depth-edge replacement.
		DilateAndEdge = 2u, // 3x3 nearest-depth MV dilation followed by the 2-texel depth-edge replacement (larp pass 1).
	};

	// The menu's choice (MvEdgeFixMode). GhostBuster goes by the game's motion vectors, so it brings the first one with it. In a scene whose vectors end
	// inside of a car's edge 20.2 of 1023 beside the car became 15.7 with GhostBuster, 17.8 with this and 7.6 with both, and where they are right nothing
	// changes (runs 53120883909 and 53115557029)
	constexpr int32_t kNever = 3;
	constexpr Mode Chosen(int32_t setting, bool ghostBuster) noexcept
	{
		return setting == 1 || setting == 2 ? static_cast<Mode>(setting) : setting == 0 && ghostBuster ? Mode::EdgeOnly : Mode::Off;
	}

	enum class SkipReason : uint32_t
	{
		None = 0u,
		Disabled,
		NoCompute,
		Shared,
		MvFormat,
		DepthFormat,
		SizeMismatch,
		CompileFailed,
	};

	constexpr uint32_t kFlagDepthInverted = 1u << 0;
	constexpr uint32_t kFlagRatioOnly = 1u << 1;

	// DXGI_FORMAT integer values for platform-independent policy checks and CPU tests.
	constexpr uint32_t kFmtR32G32B32A32Typeless = 1u;
	constexpr uint32_t kFmtR32G32B32A32Float = 2u;
	constexpr uint32_t kFmtR16G16B16A16Typeless = 9u;
	constexpr uint32_t kFmtR16G16B16A16Float = 10u;
	constexpr uint32_t kFmtR32G32Typeless = 15u;
	constexpr uint32_t kFmtR32G32Float = 16u;
	constexpr uint32_t kFmtR32G8X24Typeless = 19u;
	constexpr uint32_t kFmtD32FloatS8X24Uint = 20u;
	constexpr uint32_t kFmtR32FloatX8X24Typeless = 21u;
	constexpr uint32_t kFmtR16G16Typeless = 33u;
	constexpr uint32_t kFmtR16G16Float = 34u;
	constexpr uint32_t kFmtR32Typeless = 39u;
	constexpr uint32_t kFmtD32Float = 40u;
	constexpr uint32_t kFmtR32Float = 41u;
	constexpr uint32_t kFmtR24G8Typeless = 44u;
	constexpr uint32_t kFmtD24UnormS8Uint = 45u;
	constexpr uint32_t kFmtR24UnormX8Typeless = 46u;
	constexpr uint32_t kFmtR16Typeless = 53u;
	constexpr uint32_t kFmtR16Float = 54u;
	constexpr uint32_t kFmtD16Unorm = 55u;
	constexpr uint32_t kFmtR16Unorm = 56u;

	struct Float2
	{
		float x = 0.0f;
		float y = 0.0f;
	};

	struct ResolvedPlanes
	{
		float nearPlane = 1.0f;
		float farPlane = 1e7f;
		bool ratioOnly = true;
	};

	struct ActivationInputs
	{
		Mode mode = Mode::Off;
		bool hudComputeReady = false;
		bool wantShared = false;
		bool mvResourceValid = false;     // TEXTURE2D, SampleDesc.Count == 1, no DENY_SHADER_RESOURCE
		bool depthResourceValid = false;  // TEXTURE2D, SampleDesc.Count == 1
		bool mvFormatSupported = false;   // Format in kUnjitterFmts and device supports SRV load + UAV typed store
		bool depthFormatSupported = false;
		bool shaderReady = false;         // Root signature + PSO compiled for this MV channel count
		uint32_t mvSubrectW = 0u;
		uint32_t mvSubrectH = 0u;
		uint32_t depthSubrectW = 0u;
		uint32_t depthSubrectH = 0u;
	};

	struct ActivationDecision
	{
		bool active = false;
		Mode mode = Mode::Off;
		SkipReason reason = SkipReason::Disabled;
	};

	inline const char* SkipReasonName(SkipReason reason) noexcept
	{
		switch (reason)
		{
		case SkipReason::None: return "none";
		case SkipReason::Disabled: return "disabled";
		case SkipReason::NoCompute: return "no_compute";
		case SkipReason::Shared: return "shared";
		case SkipReason::MvFormat: return "mv_format";
		case SkipReason::DepthFormat: return "depth_format";
		case SkipReason::SizeMismatch: return "size_mismatch";
		case SkipReason::CompileFailed: return "compile_failed";
		}
		return "unknown";
	}

	inline Mode ParseModeString(std::string_view raw) noexcept
	{
		while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n'))
			raw.remove_prefix(1);
		while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n'))
			raw.remove_suffix(1);
		if (raw == "1")
			return Mode::EdgeOnly;
		if (raw == "2")
			return Mode::DilateAndEdge;
		return Mode::Off;
	}

	inline Mode ParseModeWide(std::wstring_view raw) noexcept
	{
		while (!raw.empty() && (raw.front() == L' ' || raw.front() == L'\t' || raw.front() == L'\r' || raw.front() == L'\n'))
			raw.remove_prefix(1);
		while (!raw.empty() && (raw.back() == L' ' || raw.back() == L'\t' || raw.back() == L'\r' || raw.back() == L'\n'))
			raw.remove_suffix(1);
		if (raw == L"1")
			return Mode::EdgeOnly;
		if (raw == L"2")
			return Mode::DilateAndEdge;
		return Mode::Off;
	}

	inline bool IsSupportedMvFormat(uint32_t dxgiFmt) noexcept
	{
		switch (dxgiFmt)
		{
		case kFmtR16G16Float:
		case kFmtR16G16Typeless:
		case kFmtR32G32Float:
		case kFmtR32G32Typeless:
		case kFmtR16G16B16A16Float:
		case kFmtR16G16B16A16Typeless:
		case kFmtR32G32B32A32Float:
		case kFmtR32G32B32A32Typeless:
			return true;
		default:
			return false;
		}
	}

	inline bool IsSupportedDepthFormat(uint32_t dxgiFmt) noexcept
	{
		switch (dxgiFmt)
		{
		case kFmtR32Float:
		case kFmtR32Typeless:
		case kFmtD32Float:
		case kFmtR24UnormX8Typeless:
		case kFmtR24G8Typeless:
		case kFmtD24UnormS8Uint:
		case kFmtR32FloatX8X24Typeless:
		case kFmtR32G8X24Typeless:
		case kFmtD32FloatS8X24Uint:
		case kFmtR16Unorm:
		case kFmtR16Typeless:
		case kFmtD16Unorm:
		case kFmtR16Float:
			return true;
		default:
			return false;
		}
	}

	inline ActivationDecision EvaluateActivation(const ActivationInputs& in) noexcept
	{
		ActivationDecision d{};
		d.mode = in.mode;
		if (in.mode == Mode::Off)
		{
			d.reason = SkipReason::Disabled;
			return d;
		}
		if (in.wantShared)
		{
			d.reason = SkipReason::Shared;
			return d;
		}
		if (!in.hudComputeReady)
		{
			d.reason = SkipReason::NoCompute;
			return d;
		}
		if (!in.mvResourceValid || !in.mvFormatSupported)
		{
			d.reason = SkipReason::MvFormat;
			return d;
		}
		if (!in.depthResourceValid || !in.depthFormatSupported)
		{
			d.reason = SkipReason::DepthFormat;
			return d;
		}
		if (!in.shaderReady)
		{
			d.reason = SkipReason::CompileFailed;
			return d;
		}
		if (in.mvSubrectW == 0u || in.mvSubrectH == 0u ||
			in.depthSubrectW == 0u || in.depthSubrectH == 0u ||
			in.mvSubrectW != in.depthSubrectW || in.mvSubrectH != in.depthSubrectH)
		{
			d.reason = SkipReason::SizeMismatch;
			return d;
		}
		d.active = true;
		d.reason = SkipReason::None;
		return d;
	}

	// Normalizes camera near/far planes for larp's meters() conversion.
	// - Both finite positive: near = min, far = max (or infinite 1e7 if equal).
	// - One side == 0 or non-finite and the other positive (infinite far, either (0, n) or (n, 0)):
	//   near = positive side, far = 1e7 (enters larp's f > 1e6 infinite-far branch).
	// - Both invalid: near = 1, far = 1e7, ratioOnly = true (drops the +0.1 m absolute term).
	inline ResolvedPlanes ResolvePlanesForMeters(float cameraNear, float cameraFar) noexcept
	{
		const bool nearOk = std::isfinite(cameraNear) && cameraNear > 0.0f;
		const bool farOk = std::isfinite(cameraFar) && cameraFar > 0.0f;
		if (nearOk && farOk)
		{
			const float n = std::min(cameraNear, cameraFar);
			const float f = std::max(cameraNear, cameraFar);
			return { n, (f <= n) ? 1e7f : f, false };
		}
		if (nearOk || farOk)
		{
			return { nearOk ? cameraNear : cameraFar, 1e7f, false };
		}
		return { 1.0f, 1e7f, true };
	}

	inline float RzOf(float d, bool depthInverted) noexcept
	{
		return depthInverted ? d : (1.0f - d);
	}

	inline float Meters(float rz, float nearp, float farp) noexcept
	{
		const float n = std::min(nearp, farp);
		const float f = std::max(nearp, farp);
		if (rz <= 0.0f)
			return 1e5f;
		if (f > 1e6f || f <= n)
			return n / std::max(rz, 1e-9f);
		return (n * f) / (n + std::max(rz, 0.0f) * (f - n));
	}

	// CPU mirror of kMvEdgeFixHlsl (pass 1 adapted from larp mvfg.hlsl, GPL-3.0-or-later).
	template <typename SampleMvFn, typename SampleDepthFn>
	inline Float2 ComputePixel(int x, int y, int sizeX, int sizeY, Mode mode,
		bool depthInverted, bool ratioOnly, float nearp, float farp, Float2 delta,
		SampleMvFn&& sampleMv, SampleDepthFn&& sampleDepth) noexcept
	{
		if (sizeX <= 0 || sizeY <= 0)
			return {};

		auto clampCoord = [sizeX, sizeY](int cx, int cy, int& ox, int& oy) noexcept {
			ox = std::clamp(cx, 0, sizeX - 1);
			oy = std::clamp(cy, 0, sizeY - 1);
		};
		auto rzAt = [&](int cx, int cy) noexcept -> float {
			int ox = 0, oy = 0;
			clampCoord(cx, cy, ox, oy);
			return RzOf(sampleDepth(ox, oy), depthInverted);
		};
		auto mvAt = [&](int cx, int cy) noexcept -> Float2 {
			int ox = 0, oy = 0;
			clampCoord(cx, cy, ox, oy);
			return sampleMv(ox, oy);
		};

		float bd = -1.0f;
		Float2 bm{};
		if (mode == Mode::DilateAndEdge)
		{
			for (int dy = -1; dy <= 1; ++dy)
			{
				for (int dx = -1; dx <= 1; ++dx)
				{
					const float d = rzAt(x + dx, y + dy);
					if (d > bd)
					{
						bd = d;
						bm = mvAt(x + dx, y + dy);
					}
				}
			}
		}
		else
		{
			bd = rzAt(x, y);
			bm = mvAt(x, y);
		}

		if (bd > 0.0f)
		{
			static constexpr int kDirs[8][2] = {
				{ 1, 0 }, { 1, 1 }, { 0, 1 }, { -1, 1 },
				{ -1, 0 }, { -1, -1 }, { 0, -1 }, { 1, -1 }
			};
			Float2 ms[17]{};
			float ds[17]{};
			float fd = 1e30f;
			Float2 fm{};
			for (int i = 0; i < 17; ++i)
			{
				const int step = (i == 0) ? 0 : (1 + ((i - 1) >> 3));
				const int ox = (i == 0) ? x : (x + kDirs[(i - 1) & 7][0] * step);
				const int oy = (i == 0) ? y : (y + kDirs[(i - 1) & 7][1] * step);
				ms[i] = mvAt(ox, oy);
				ds[i] = rzAt(ox, oy);
				if (i > 0)
				{
					const float dClamped = std::max(ds[i], 0.0f);
					if (dClamped < fd)
					{
						fd = dClamped;
						fm = ms[i];
					}
				}
			}

			const float zn = Meters(bd, nearp, farp);
			const float zf = Meters(fd, nearp, farp);
			const float threshold = ratioOnly ? (zn * 1.2f) : (zn * 1.2f + 0.1f);
			if (zf > threshold)
			{
				float best = -1.0f;
				for (int j = 0; j < 17; ++j)
				{
					if (ds[j] > bd * 0.9f)
					{
						const float dx = ms[j].x - fm.x;
						const float dy = ms[j].y - fm.y;
						const float e = std::sqrt(dx * dx + dy * dy);
						if (std::isfinite(e) && e > best)
						{
							best = e;
							bm = ms[j];
						}
					}
				}
			}
		}

		if (std::isfinite(bm.x) && std::isfinite(bm.y))
		{
			bm.x += delta.x;
			bm.y += delta.y;
		}
		return bm;
	}
}
