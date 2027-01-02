// The dlssg-to-xefg tab of OptiScaler's menu. Its settings are kept in [Plugin.<name>] of OptiScaler.ini when this dll
// is in OptiScaler's custom\<name>\dlssg, without OptiScaler the defaults are used
#pragma once

#include "WaveMatrix.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace Plugin
{
	// The tab's Variant: what the network port's kernels run on
	// The numbers are the ones the Windows version saves
	enum class WaveMatrices : int32_t
	{
		Off, // Stock: XeFG's own shaders
		Auto, // FrameGenerator.cpp's PickWaveMatrix
		CooperativeMatrix = 4,
		DotProduct,
		Cuda,
	};

	// Each starts with its environment variable, else OptiScaler.ini's key, else the default here (Settings.h, Plugin.cpp's Load)
	struct Options
	{
		// What the dll's own kernels for whole parts of the default network (NetworkPort) run on, where the GPU has it
		std::atomic<WaveMatrices> waveMatrices = WaveMatrices::Auto;
		// Model 16, XeFG's multi-frame network, in the place of model 18. Only where its shaders are (XeFG::WithoutMultiFrame), and not for
		// motion vectors with the jitter in them. Sharper edges and Cleaner UI are model 18's
		std::atomic_bool multiFrame = false;
		// XeFG interpolates the UI with the scene. Off lets it composite the UI from the game's HUDless color, where
		// the game gives one
		std::atomic_bool uiInterpolation = true;
		// 3X and 4X: XeFG's flow nets run at 0.5 like they do above 4X and at chosen times, so that the generated frames of
		// a pair share them (NetworkPort::Pair). Default network. Always on, there's only a variable to compare (Settings.h)
		std::atomic_bool shareFlows = true;
		// Depth and motion vectors that come at the back buffer's size, or up to 1.9 times smaller, go to XeFG at half of
		// it per axis (FrameGenerator::CaptureInputs). Ones of its size keep their edges by quarters of a cell, where the
		// motion map runs (shaders/HalfInputs.hlsl)
		std::atomic_bool halfInputs = true;
		// The final blend is the dll's own, which samples moving textures sharper (shaders/SharpBlend.hlsl). Default network
		std::atomic_bool sharpBlend = true;
		// Motion is looked up once per motion vector, for the same image but for rounding (shaders/XeFGMotionMap.hlsl). Needs
		// sharpBlend, and motion vectors smaller than the output. 10 to 16% faster on RDNA4, 15% on RDNA3 (RX 7900 XTX), 26%
		// on Pascal (GTX 1080, XeFG's own shaders), not measured on other GPUs
		std::atomic_bool motionMap = true;
		// With the motion map: a pixel keeps the vector that landed on it up to the frame's border, where XeFG goes over to the game's own
		// there by a dither (shaders/XeFGWarps.hlsli)
		std::atomic_bool sharperEdge = true;
		// While the UI is interpolated: what of it stays in its place is kept as it is, and no copies of it are carried along with
		// the scene (shaders/XeFGStillUi.hlsl). Goes with the motion map
		std::atomic_bool cleanUi = true;
		// How strongly, in %, 0 to 200. Over 100 it takes less to count as UI, and UI that changes more is kept. 0 is off
		std::atomic<int32_t> cleanUiStrength = 100;
		// DLSSG_TO_XEFG_STOCK=1: plain XeFG, the tweaks above are off and with them what has no setting (SpeedTest::XeFGAlone)
		std::atomic_bool stock = false;
		// Not saved. The second colors what Cleaner UI marked
		std::atomic_bool debugLines = false;
		std::atomic_bool cleanUiOverlay = false;
	};

	inline Options options;

	enum class Support : int32_t
	{
		Unknown, // no frame was generated yet
		Yes,
		No,
	};

	// What the GPU and driver have for the network port's kernels: int8 cooperative matrices, int8 dot products, and CUDA kernels on
	// NVIDIA's tensor cores
	inline std::atomic<Support> cooperativeMatrices = Support::Unknown;
	inline std::atomic<Support> dotProducts = Support::Unknown;
	inline std::atomic<Support> cuda = Support::Unknown;
	// Cleaner UI's passes ran in the last generated frame
	inline std::atomic_bool cleanUiRan = false;
	// The game gave a HUDless color with its last real frame
	inline std::atomic_bool hudlessProvided = false;
	// One real frame of the frame generator that ran last
	struct Status
	{
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t generatedFrames = 0; // between two real frames
		bool hudless = false;
		WaveMatrix::Path waveMatrix = WaveMatrix::Path::None;
		uint32_t model = 18;
		bool failed = false; // no XeFG context
		bool hdr16 = false;  // 16-bit HDR (scRGB) back buffer, XeFG gets it as HDR10
		// Why the last real frame's generated ones aren't all there, the real frame is shown in their place. Empty: they are
		std::string problem;
	};

	void Report(const Status& status);
} // namespace Plugin
