// D3D12 GPU compute passes for the 3-Tier Adaptive HUD Protection system:
// - Tier 1 Guard: 1/16-pixel |Real - Hudless| diff counter (non-blocking ring-buffered readback, 0 GPU stall)
// - Tier 2 Composite: 3x3 dilated |Real - Hudless| > tolerance HUD composite onto generated output (xmx_hud_composite)
// - Tier 3 Hybrid (Tone-Map Match + Static HUD Mask):
//     * Lazy-allocated inline 256-bin log-luminance median LUT (MFG-Unlocker V1.7.2) for dynamic/HDR-mismatched UI
//     * Temporal per-pixel stability map + static-HUD composite for fixed UI (crosshairs, static HUD bars/text)
#pragma once

#include "HudGrain.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

class HudTierPass
{
public:
	HudTierPass() = default;
	~HudTierPass();

	HudTierPass(const HudTierPass&) = delete;
	HudTierPass& operator=(const HudTierPass&) = delete;

	// Initializes pipelines once per device (dynamically loads d3dcompiler_47.dll; returns false gracefully if absent).
	bool EnsureInitialized(ID3D12Device* device, uint32_t width, uint32_t height) noexcept;

	// True once compute pipelines and buffers are ready.
	bool Available() const noexcept { return pipelinesReady_ && resourcesReady_; }

	// Returns whether a resource's format can be bound directly as a D3D12 RWTexture2D<float4> UAV.
	static bool IsUavCompatibleFormat(DXGI_FORMAT format) noexcept;

	// Returns whether a backbuffer format is supported by Tier 4 Tone-Map Match (10-bit or 8-bit UNORM, non-sRGB).
	static bool IsToneMapMatchSupported(DXGI_FORMAT backbufferFormat) noexcept;

	// Polls the 2-frame-old ring-buffered readback slot (non-blocking, zero GPU flush/stall).
	// Returns true and writes fraction in [0, 1] and whether it came from Tier 4 tone-matched HUDless. Not for a frame whose film grain was counted as
	// interface: with one the next frames go by HudGrain.h, if LetGrainPass has it on
	bool PollDiffFraction(float& outFraction, bool& outFromToneMatched) noexcept;
	bool PollStaticFraction(float& outFraction) noexcept;

	// Advances the ring-buffer slot once per real frame (call at start of CaptureRealFrame).
	void BeginRealFrame() noexcept;

	// Whether a film grain that the game adds after its picture without interface goes along with the generated scene in Tier 2 and 3, in place of being
	// taken for interface. Once a real frame, before PollDiffFraction
	void LetGrainPass(bool on) noexcept;

	// Tier 1 Guard (analyze-only): counts 1/16 sampled pixels where |Real - Hudless| > tolerance.
	// forComposite: it stands in for Tier 2's pass, which would leave a film grain alone, so that isn't counted either.
	// Preserves resource states (realState / hudlessState).
	void RecordHudDiffGuard(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* realTex, D3D12_RESOURCE_STATES realState,
		ID3D12Resource* hudlessTex, D3D12_RESOURCE_STATES hudlessState, bool forComposite = false) noexcept;

	// Tier 2 Composite: runs 3x3 dilated |Real - Hudless| > tolerance and writes HUD pixels from Real onto Output
	// (or magenta when debugMagenta is true). Also updates the 1/16 diff counter when updateCounter is true.
	// Preserves resource states (realState / hudlessState / outputState).
	void RecordHudDiffComposite(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* realTex, D3D12_RESOURCE_STATES realState,
		ID3D12Resource* hudlessTex, D3D12_RESOURCE_STATES hudlessState,
		ID3D12Resource* outputTex, D3D12_RESOURCE_STATES outputState,
		bool updateCounter, bool debugMagenta, bool fromToneMatched = false,
		bool useAlpha = false, bool debugAlphaGray = false,
		ID3D12Resource* prevRealTex = nullptr, ID3D12Resource* prevHudlessTex = nullptr) noexcept;
	// useAlpha: what is behind a translucent interface moves with the generated frame (kHudAlphaHlsl). It takes the earlier real frame as well, with
	// and without the interface, in the same states as the later one. Whether it can on this device and for this output:
	bool CanBlendAlpha(DXGI_FORMAT outputFormat) const noexcept;

	// Tier 4 Tone-Map Match (lazy-allocated, 0 VRAM/cost when unused; async PSO compile = zero 500ms timeout):
	// toneMapMode: 0 = Auto (1D 256-bin LUT, auto-promotes to 3D Bilateral Grid on residual spatial mismatch),
	//              1 = 1D 256-bin LUT only, 2 = 3D Bilateral Grid (amortized fit every 4 real frames or on forceRefit).
	// Writes the tone-matched HUD-less texture into ping-pong slot (0 or 1), leaving it in matchedOutputState.
	// Returns the matched texture pointer on success, or nullptr if unavailable/unsupported.
	ID3D12Resource* RecordToneMapMatch(ID3D12GraphicsCommandList* cmdList,
		uint32_t frameSlot, bool wantShared,
		ID3D12Resource* realTex, D3D12_RESOURCE_STATES realState,
		ID3D12Resource* hudlessTex, D3D12_RESOURCE_STATES hudlessState,
		D3D12_RESOURCE_STATES matchedOutputState,
		int32_t toneMapMode = 0, bool forceRefit = false) noexcept;

	// Active Tone-Map Matcher mode for UI telemetry: 0 = Off, 1 = 1D LUT, 2 = 3D Bilateral Grid.
	int32_t ActiveToneMapMode() const noexcept { return activeToneMapMode_; }

	// Opt-in split-screen debug comparison (0% overhead when not called):
	// Left of splitPos shows realTex (original frame), divider is cyan, right keeps outputTex.
	void RecordSplitCompare(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* realTex, D3D12_RESOURCE_STATES realState,
		ID3D12Resource* outputTex, D3D12_RESOURCE_STATES outputState,
		float splitPos) noexcept;

	// Tier 3 Update: compares CurrReal vs PrevReal on each real frame, updating the R8_UINT stability texture
	// and counting 1/16 sampled static-HUD pixels (count >= 4). Preserves resource states.
	void RecordStaticHudUpdate(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* currRealTex, D3D12_RESOURCE_STATES currState,
		ID3D12Resource* prevRealTex, D3D12_RESOURCE_STATES prevState,
		bool resetHistory) noexcept;

	// Tier 3 Composite: copies pixels with staticCount >= 4 from CurrReal onto Output (or magenta in debug mode).
	// Preserves resource states (currState / outputState).
	void RecordStaticHudComposite(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* currRealTex, D3D12_RESOURCE_STATES currState,
		ID3D12Resource* outputTex, D3D12_RESOURCE_STATES outputState,
		bool debugMagenta) noexcept;

	// Fused Tier 3 Hybrid Composite: combines 3x3 dilated |Real - Hudless| diff and Static-HUD Mask (staticCount >= 4)
	// in a single compute pass (1/2 VRAM bandwidth, 0 intermediate UAV barrier).
	// Software motion-vector unjitter for XMX Port / CUDA / WMMA (model 16) when game submits jittered MVs:
	// reads the source mvecs texture (SRV) and writes unjittered MVs into our private mvecs copy (UAV),
	// removing (prevJitter - curJitter) / mvecScale without requiring typed UAV loads (cs_5_0 FXC safe).
	bool CanUnjitterMotionVectors(DXGI_FORMAT format) const noexcept;
	void RecordUnjitterMotionVectors(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* srcMvecsTex, D3D12_RESOURCE_STATES srcMvecsState,
		ID3D12Resource* dstMvecsTex, D3D12_RESOURCE_STATES dstMvecsState,
		uint32_t baseX, uint32_t baseY, uint32_t sizeX, uint32_t sizeY,
		float deltaRawX, float deltaRawY) noexcept;

	// Opt-in MV edge pre-pass (v17r77, XEFG_MV_EDGE_FIX=1|2): reads source mvecs (t0) and our readable
	// depth copy (t1) and writes cleaned MVs (with optional folded unjitter delta) into frame.mvecs (u0).
	bool IsMvEdgeFixMvFormatSupported(DXGI_FORMAT mvFormat) const noexcept;
	bool IsMvEdgeFixShaderReady(DXGI_FORMAT mvFormat) const noexcept;
	static DXGI_FORMAT MvEdgeFixDepthSrvFormat(DXGI_FORMAT depthFormat) noexcept;
	bool CanMvEdgeFix(DXGI_FORMAT mvFormat, DXGI_FORMAT depthFormat) const noexcept;
	void RecordMvEdgeFix(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* srcMvecsTex, D3D12_RESOURCE_STATES srcMvecsState,
		ID3D12Resource* depthTex, D3D12_RESOURCE_STATES depthState,
		ID3D12Resource* dstMvecsTex, D3D12_RESOURCE_STATES dstMvecsState,
		uint32_t mvBaseX, uint32_t mvBaseY,
		uint32_t depthBaseX, uint32_t depthBaseY,
		uint32_t sizeX, uint32_t sizeY,
		float deltaRawX, float deltaRawY,
		uint32_t flags, float nearPlane, float farPlane, uint32_t mode) noexcept;

	bool HasHybridComposite() const noexcept { return hybridRootSig_.Get() != nullptr && psoHybridComposite_.Get() != nullptr; }
	void RecordHybridHudComposite(ID3D12GraphicsCommandList* cmdList,
		ID3D12Resource* realTex, D3D12_RESOURCE_STATES realState,
		ID3D12Resource* hudlessTex, D3D12_RESOURCE_STATES hudlessState,
		ID3D12Resource* outputTex, D3D12_RESOURCE_STATES outputState,
		bool updateCounter, bool debugMagenta, bool fromToneMatched = false) noexcept;

	// The copy of a generated frame for cards that can't read one of its format where they write it
	bool HasTransientScratch() const noexcept { return copyScratch_ != nullptr; }
	bool ReleaseTransientScratch() noexcept;

private:
	static constexpr uint32_t kReadbackSlots = 4; // 4-frame readback ring prevents races on 3+ frames-in-flight DLSS-G pacer queues
	static constexpr uint32_t kDescriptorBlocks = 96; // 96-block ring * 7 descriptors = 672 descriptors (safe across 8+ frames in flight at 6x MFG)
	static constexpr uint32_t kDescriptorsPerBlock = 7; // t0, t1, [t2], [t3], [t4], u0, u1
	static constexpr uint32_t kToneMatchDescSlots = 32; // 32-slot ring * 3 descriptors = 96 descriptors (never mutates in-flight descriptors)

	bool CreatePipelines(ID3D12Device* device) noexcept;
	bool CreateResources(ID3D12Device* device, uint32_t width, uint32_t height) noexcept;
	struct ToneMatchCompileJob
	{
		Microsoft::WRL::ComPtr<ID3D12Device> device;
		Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig;
		Microsoft::WRL::ComPtr<ID3D12PipelineState> pso[5];
		std::atomic<bool> cancel{ false };
		std::atomic<uint8_t> state{ 0 }; // 0 = compiling, 1 = ready, 2 = failed
	};

	struct BilateralCompileJob
	{
		Microsoft::WRL::ComPtr<ID3D12Device> device;
		Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig;
		Microsoft::WRL::ComPtr<ID3D12PipelineState> pso[4]; // clear, accum, solve, apply
		std::atomic<bool> cancel{ false };
		std::atomic<uint8_t> state{ 0 }; // 0 = compiling, 1 = ready, 2 = failed
	};

	bool EnsureToneMapMatchReady(ID3D12Device* device, DXGI_FORMAT backbufferFormat, bool wantShared) noexcept;
	bool EnsureBilateralMatchReady(ID3D12Device* device, DXGI_FORMAT backbufferFormat, bool wantShared) noexcept;
	void StopToneMatchCompile() noexcept;
	void StopBilateralCompile() noexcept;
	void ReleaseToneMapMatchResources() noexcept;
	void ReleaseResources() noexcept;
	uint32_t AllocDescriptorBlock() noexcept;
	// The copy of a generated frame, for a pass that can't read the frame itself. The formats and sizes are the output's
	bool EnsureCopyScratch(const D3D12_RESOURCE_DESC& outDesc) noexcept;
	// Around a pass that counts what differs, and looks for a film grain: to the counter in COPY_DEST, and from it in COPY_SOURCE to this frame's slot
	void ZeroDiffCounter(ID3D12GraphicsCommandList* cmdList, bool look) noexcept;
	void KeepDiffCounter(ID3D12GraphicsCommandList* cmdList, bool fromToneMatched, bool look, bool byGrain) noexcept;
	// Whether the real frame has a film grain, as part of a pass that counts: both textures are in NON_PIXEL_SHADER_RESOURCE, the counter is a UAV
	void DispatchGrainLook(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* realTex, ID3D12Resource* hudlessTex) noexcept;
	bool LooksForGrain(DXGI_FORMAT outputFormat) const noexcept { return grainOn_ && !grainRefused_ && psoGrainLook_ && CanBlendAlpha(outputFormat); }

	Microsoft::WRL::ComPtr<ID3D12Device> device_;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoDiffGuard_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoDiffComposite_;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> alphaRootSig_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoDiffAlphaUav_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoDiffAlphaCopy_;
	bool typedUavLoadAdditionalFormats_ = false;
	bool typedUavLoadFmtSupported_[4]{}; // RGBA8_UNORM, BGRA8_UNORM, R10G10B10A2_UNORM, R16G16B16A16_FLOAT
	uint64_t lastHudAlphaLogKey_ = 0;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoGrainLook_;
	HudTier::HudGrainWatch grain_;
	bool grainOn_ = false;      // the option
	bool grainRefused_ = false; // this output can't be read, so there's no going by it
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoStaticUpdate_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoStaticComposite_;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> unjitterRootSig_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoUnjitterMv2_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoUnjitterMv4_;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> mvEdgeFixRootSig_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoMvEdgeFix2_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoMvEdgeFix4_;
	bool unjitterFormatSupported_[4]{}; // R16G16F, R32G32F, R16G16B16A16F, R32G32B32A32F
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoSplitCompare_;
	Microsoft::WRL::ComPtr<ID3D12RootSignature> hybridRootSig_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> psoHybridComposite_;
	Microsoft::WRL::ComPtr<ID3D12Resource> copyScratch_;
	DXGI_FORMAT copyScratchFormat_ = DXGI_FORMAT_UNKNOWN;

	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> srvUavHeap_;
	uint32_t descSize_ = 0;
	uint32_t descBlockCursor_ = 0;

	// Tier 3 temporal stability map (R8_UINT, width x height)
	Microsoft::WRL::ComPtr<ID3D12Resource> staticCountTex_;
	// 16-byte GPU counter buffer (uint[0] = diffCount, uint[1] = staticCount)
	Microsoft::WRL::ComPtr<ID3D12Resource> counterGpu_;
	Microsoft::WRL::ComPtr<ID3D12Resource> counterZeroUpload_;
	Microsoft::WRL::ComPtr<ID3D12Resource> counterReadback_[kReadbackSlots];
	const uint32_t* mappedReadback_[kReadbackSlots]{};
	bool readbackHasDiff_[kReadbackSlots]{};
	bool readbackDiffFromToneMatch_[kReadbackSlots]{};
	bool readbackLooked_[kReadbackSlots]{};   // for a film grain
	bool readbackByGrain_[kReadbackSlots]{};  // it was left alone there
	bool readbackHasStatic_[kReadbackSlots]{};

	// Tier 4 Tone-Map Match lazy resources (allocated only if Tier 4 actually activates; 0 VRAM on normal games)
	Microsoft::WRL::ComPtr<ID3D12RootSignature> toneMatchRootSig_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> toneMatchPso_[5]; // clear, accumulate, median, fill, apply
	Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> toneMatchHeap_;
	uint32_t toneMatchDescCursor_ = 0;
	Microsoft::WRL::ComPtr<ID3D12Resource> toneMatchHistogram_;   // 3 * 256 * 1024 * 4 = 3 MiB
	Microsoft::WRL::ComPtr<ID3D12Resource> toneMatchLut_;         // 3 * 256 * 4 = 3 KiB
	static constexpr uint32_t kToneMatchFrameSlots = 3u;
	Microsoft::WRL::ComPtr<ID3D12Resource> toneMatchOutput_[kToneMatchFrameSlots]; // 3-slot matched HUDless ring
	DXGI_FORMAT toneMatchFormat_ = DXGI_FORMAT_UNKNOWN;
	bool toneMatchShared_ = false;
	std::shared_ptr<ToneMatchCompileJob> toneMatchCompileJob_;
	std::thread toneMatchCompileThread_;
	bool toneMatchPipeAttempted_ = false;
	bool toneMatchPipeReady_ = false;
	bool toneMatchResReady_ = false;

	// Tier 4 3D Bilateral-Grid Tone-Map Matcher (async compiled, amortized fit every 4 real frames)
	Microsoft::WRL::ComPtr<ID3D12RootSignature> bilateralRootSig_;
	Microsoft::WRL::ComPtr<ID3D12PipelineState> bilateralPso_[4]; // clear, accum, solve, apply
	Microsoft::WRL::ComPtr<ID3D12Resource> bilateralStats_;       // gridW * gridH * 8 * 22 * 4 bytes (~169 KiB @ 1440p)
	Microsoft::WRL::ComPtr<ID3D12Resource> bilateralModel_;       // gridW * gridH * 8 * 12 * 4 bytes (~92 KiB @ 1440p)
	uint32_t bilateralCellsX_ = 0;
	uint32_t bilateralCellsY_ = 0;
	std::shared_ptr<BilateralCompileJob> bilateralCompileJob_;
	std::thread bilateralCompileThread_;
	bool bilateralPipeAttempted_ = false;
	bool bilateralPipeReady_ = false;
	bool bilateralResReady_ = false;
	bool bilateralHasValidModel_ = false;
	uint32_t bilateralFrameCounter_ = 0;
	uint32_t toneMatchHighResidualCount_ = 0;
	bool autoPromotedBilateral_ = false;
	int32_t activeToneMapMode_ = 0;

	uint32_t readbackSlot_ = 0;
	uint64_t realFrameCount_ = 0;
	uint64_t staticReadbackFrameCounter_ = 0;

	uint32_t width_ = 0;
	uint32_t height_ = 0;
	bool initAttempted_ = false;
	bool pipelinesReady_ = false;
	bool resourcesReady_ = false;
};
