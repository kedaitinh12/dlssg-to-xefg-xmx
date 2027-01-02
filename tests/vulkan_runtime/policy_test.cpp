// Checks src/vulkan/VulkanPolicy.h, the decisions of the Vulkan runtime that need neither Vulkan nor Windows: when a batch
// of generated frames starts, which outputs an evaluation records, how the game's formats and camera map to what XeFG
// reads, and what each reason code means. The values it expects are written out here from MFG-Unlocker's own policy
// (xess/ngx_provider_policy.h and xess/standalone_policy.h) and from the formats' registry values, not computed from the
// header's code.
#include <algorithm>
#include "DriverOptimize.h"
#include "vulkan/VulkanPolicy.h"
#include "MfgPort/OpticalD3d12Policy.h"
#include <fstream>
#include "HudTierPolicy.h"
#include "CleanTrailsPolicy.h"
#include "GamePause.h"
#include "CurvedFrames.h"
#include "InterpolationTimePolicy.h"
#include <string_view>
#include <limits>
#include "HwSpin.h"
#include "ShutdownAdmission.h"
#include "CadenceDiagnostics.h"
#include "FgResetPolicy.h"
#include "CameraFit.h"
#include "SkipHint.h"
#include "MfgPort/Wmma/BarrierCount.h"
#include "rr/RrSwitches.h"
#include "rr/RrSizes.h"
#include "rr/RrCamera.h"
#include "rr/VkRecordings.h"

#include <cmath>
#include "XeFgEnabler.h"
#include "HwFlipQueue.h"
#include "DredAttribution.h"
#include "MfgPort/Wmma/MfgUNetChainPolicy.h"
#include "MfgPort/Wmma/WmmaLayerMaskPolicy.h"
#include "MfgPort/Cuda/CudaPolicy.h"
#include "MfgPort/FallbackFlowScalePolicy.h"
#include "MfgPort/DeepReusePolicy.h"
#include "Timing/AbPolicy.h"
#include "StallWatchdog.h"
#include "pacing/HostPresentWaitPolicy.h"
#include "MfgPort/Dp4aPerformancePolicy.h"
#include "vulkan/VulkanDp4aPolicy.h"
#include "MfgPort/NetworkPortPolicy.h"
#include "MfgPort/Dp4aFastKernels.h"
#include "MfgPort/HagsPolicy.h"
#include "GameReadsDonePolicy.h"
#include "host/HostReadsDonePolicy.h"
#include "WarpProbePolicy.h"
#include "QueueProbePolicy.h"
#include "OverlapPolicy.h"
#include "MfgPort/Dp4aShaders/PortDot.h"
#include "vulkan/Vkd3dInteropPolicy.h"
#include "AmdLinAlgUnlockPolicy.h"
#include "EvalDiagnosticsPolicy.h"
#include "MfgPort/Wmma/DispatchGraphPolicy.h"
#include "MfgPort/Wmma/VariantSelectionPolicy.h"
#include "MfgPort/Wmma/LayerBenchPolicy.h"
#include "MfgPort/ExecuteGuard.h"
#include "Plugin.h"
#include "MfgPort/SplatPaddedPolicy.h"
#include "host/XeFgHostPolicy.h"
#include "host/HostFrameTime.h"
#include "host/HostShown.h"
#include "DriverEvents.h"
#include "ContextLifecycle.h"
#include "pacing/PacingPolicy.h"
#include "pacing/HostPresentWaitPolicy.h"
#include "MfgPort/ModelPortPolicy.h"
#include "NGX.h"
#include "MfgPort/Wmma/RecordingTableRegistry.h"
#include "RealVendorPolicy.h"
#include "PluginDiagnostics.h"
#include "FenceStatus.h"
#include "Timing/MfgCopiesPolicy.h"
#include "Timing/MfgOutputsPolicy.h"
#include "InitTimingPolicy.h"
#include "DlssgIdlePolicy.h"
#include "LogDirPolicy.h"
#include "BridgeFaultTestPolicy.h"
#include "OptiLogMirror.h"
#include "HudShaderCache.h"
#include "EvenSteps.h"
#include "../third_party/scene_feed/scene_feed/mip_bias_policy.h"
#include "LastView.h"
#include "LongFrames.h"
#include "ShortFreeze.h"
#include "KeptEntries.h"
#include "WriteSoon.h"
#include "WhyNotLoaded.h"
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <string>
#include <tuple>

static int failures = 0;
static int checks = 0;

#define CHECK(cond)                                                                                                   \
	do                                                                                                                \
	{                                                                                                                 \
		checks++;                                                                                                     \
		if (!(cond))                                                                                                  \
		{                                                                                                             \
			failures++;                                                                                               \
			std::printf("FAIL line %d: %s\n", __LINE__, #cond);                                                       \
		}                                                                                                             \
	} while (0)

static bool Near(float a, float b, float tolerance = 1e-5f)
{
	return std::fabs(a - b) <= tolerance * std::fmax(1.0f, std::fabs(b));
}

using VulkanPolicy::OutputRange;

// DeltaTurn.glsl and DeltaTurn.hlsli as they are, with what they take of their languages
namespace turn_shaders
{
	struct vec2
	{
		double x = 0.0, y = 0.0;
		vec2(double a, double b) : x(a), y(b) {}
	};
	struct vec3
	{
		double x = 0.0, y = 0.0, z = 0.0;
		vec3(double a, double b, double c) : x(a), y(b), z(c) {}
	};
	inline vec2 operator-(vec2 a, vec2 b) { return { a.x - b.x, a.y - b.y }; }
	inline vec2 operator*(double a, vec2 b) { return { a * b.x, a * b.y }; }
	inline vec2 operator/(vec2 a, double b) { return { a.x / b, a.y / b }; }
	inline vec2 operator/(double a, vec2 b) { return { a / b.x, a / b.y }; }
	inline vec3 operator*(vec3 a, double b) { return { a.x * b, a.y * b, a.z * b }; }
	inline double dot(vec2 a, vec2 b) { return a.x * b.x + a.y * b.y; }
	inline double max(double a, double b) { return a > b ? a : b; }
	inline double clamp(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }
	inline double exp2(double v) { return std::exp2(v); }
	inline int bitfieldExtract(int v, int at, int bits) { return static_cast<int>(static_cast<unsigned>(v) << (32 - at - bits)) >> (32 - bits); }
	using uint = unsigned;
	using float2 = vec2;
	using float3 = vec3;
	uint given = 0u;
	double ratio = 1.0;
	vec2 inverseSize{ 1.0, 1.0 };
#define TURN given
#define TURN_TIME ratio
#define INVERSE_SIZE inverseSize
	namespace glsl
	{
#include "../../third_party/delta_fg/DeltaTurn.glsl"
	}
	namespace hlsl
	{
#include "../../third_party/delta_fg/DeltaTurn.hlsli"
	}
#undef TURN
#undef TURN_TIME
#undef INVERSE_SIZE
}

// A game that runs at `every` ms a frame and looks of the watchdog's, until `until`
static void TestKeptEntries()
{
	struct Entry { int name; bool used; };
	std::vector<Entry> entries{ { 1, false }, { 2, true }, { 3, false }, { 4, true } };
	const auto names = [&] { int all = 0; for (const Entry& e : entries) all = all * 10 + e.name; return all; };
	CHECK(KeptEntries::MakeRoom(entries, 5) && names() == 1234); // there is room
	CHECK(KeptEntries::MakeRoom(entries, 4) && names() == 124); // the last of the unused ones
	CHECK(KeptEntries::MakeRoom(entries, 3) && names() == 24);
	CHECK(!KeptEntries::MakeRoom(entries, 2) && names() == 24); // all in use
	entries = { { 1, false }, { 2, true }, { 3, false }, { 4, true } };
	KeptEntries::UsedFirst(entries);
	CHECK(names() == 2413);
	// A hundred starts of two new ones each, among ten that every start has: those ten are there every time
	entries.clear();
	int next = 100;
	for (int start = 0; start < 100; ++start)
	{
		for (Entry& e : entries)
			e.used = false;
		for (int i = 0; i < 12; ++i)
		{
			const int name = i < 10 ? i : next++;
			const auto it = std::find_if(entries.begin(), entries.end(), [&](const Entry& e) { return e.name == name; });
			CHECK((it != entries.end()) == (start > 0 && i < 10));
			if (it != entries.end())
				it->used = true;
			else if (KeptEntries::MakeRoom(entries, 16))
				entries.push_back({ name, true });
		}
		KeptEntries::UsedFirst(entries);
		CHECK(entries.size() <= 16);
	}
}

static void TestCoarseReuse()
{
	// The coarse flow net of an earlier picture. '1': its last layer goes by what the others found before
	using namespace xefg_deep_reuse;
	uint64_t picture = 0u;
	const auto run = [&](Coarse& coarse, int32_t every, uint32_t pictures, auto&& change, uint32_t count = 1u) {
		std::string said;
		for (uint32_t p = 0u; p < pictures; ++p)
		{
			++picture;
			Frame f{ 1u, count, 7u, picture };
			uint64_t size = 60u;
			change(p, f, size);
			said += coarse.Take(every, f, size) ? '1' : '0';
		}
		return said;
	};
	const auto none = [](uint32_t, Frame&, uint64_t&) {};
	{
		Coarse a, b, c, off;
		CHECK(run(a, 2, 7u, none) == "0010101");
		CHECK(run(b, 3, 8u, none) == "01011011");
		CHECK(run(c, 6, 13u, none) == "0111101111101");
		CHECK(run(off, 1, 3u, none) == "000");
	}
	{
		// Together with the first place of the U-Net's inner layers: after the first picture one of the two at a time, so none is as long as without
		Coarse coarse;
		Places places;
		for (uint32_t p = 0u; p < 20u; ++p)
		{
			const Frame f{ 1u, 1u, 7u, ++picture };
			const bool one = coarse.Take(2, f, 60u), other = places.Take(2, f, 960u);
			CHECK(p == 0u ? !one && !other : one != other);
		}
	}
	{
		Coarse coarse;
		run(coarse, 6, 7u, none);
		// A cut: then and for the picture after it. And a turn that begins
		CHECK(run(coarse, 6, 4u, [](uint32_t p, Frame& f, uint64_t&) { f.cut = p == 1u; }) == "1001");
		CHECK(run(coarse, 6, 4u, [](uint32_t p, Frame& f, uint64_t&) { f.turn = p >= 1u ? 0.05f : 0.0f; }) == "1011");
		// Another size, another context, another multiplier, and a picture for which nobody asked
		run(coarse, 6, 2u, none);
		CHECK(run(coarse, 6, 2u, [](uint32_t, Frame&, uint64_t& size) { size = 30u; }) == "01");
		CHECK(run(coarse, 6, 2u, [](uint32_t, Frame& f, uint64_t&) { f.of = 8u; }) == "01");
		CHECK(run(coarse, 6, 2u, none, 3u) == "01");
		++picture;
		CHECK(run(coarse, 6, 2u, none, 3u) == "01");
	}
	{
		// Each of three frames of a pair with flows of its own: they write over each other, so all of them run
		Coarse coarse;
		bool any = false;
		for (uint32_t p = 0u; p < 10u; ++p)
		{
			++picture;
			for (uint32_t place = 1u; place <= 3u; ++place)
				any = any || coarse.Take(6, Frame{ place, 3u, 7u, picture }, 60u);
		}
		CHECK(!any);
	}
}

static void TestRootPart()
{
	const auto container = [](const std::vector<std::pair<const char*, std::vector<uint8_t>>>& parts) {
		std::vector<uint8_t> all(32u + 4u * parts.size());
		const auto put = [&](size_t at, uint32_t value) { std::memcpy(all.data() + at, &value, 4u); };
		std::memcpy(all.data(), "DXBC", 4u);
		put(28u, static_cast<uint32_t>(parts.size()));
		for (size_t i = 0; i < parts.size(); ++i)
		{
			put(32u + 4u * i, static_cast<uint32_t>(all.size()));
			const uint32_t size = static_cast<uint32_t>(parts[i].second.size());
			all.insert(all.end(), parts[i].first, parts[i].first + 4);
			all.insert(all.end(), reinterpret_cast<const uint8_t*>(&size), reinterpret_cast<const uint8_t*>(&size) + 4);
			all.insert(all.end(), parts[i].second.begin(), parts[i].second.end());
		}
		return all;
	};
	const auto part = [](const std::vector<uint8_t>& bytes) { const auto p = KeptEntries::RootPart(bytes); return std::vector<uint8_t>(p.begin(), p.end()); };
	const std::vector<uint8_t> root{ 1, 2, 3, 4, 5 };
	const auto alone = container({ { "RTS0", root } }), shader = container({ { "SHEX", { 9, 9, 9 } }, { "RTS0", root }, { "STAT", { 7 } } });
	CHECK(part(alone) == root && part(shader) == root);
	const auto none = container({ { "SHEX", { 9, 9, 9 } } }), empty = container({ { "RTS0", {} } });
	CHECK(part(none) == none && part(empty) == empty);
	const std::vector<uint8_t> other{ 'D', 'X', 'B', 'D', 1, 2 };
	CHECK(part(other) == other && part({}).empty());
	// Cut short anywhere, or with any byte changed: never beyond the end
	for (size_t n = 0; n < shader.size(); ++n)
	{
		const std::vector<uint8_t> cut(shader.begin(), shader.begin() + static_cast<std::ptrdiff_t>(n));
		CHECK(part(cut).size() <= n);
		auto wrong = shader;
		wrong[n] = 0xFFu;
		CHECK(part(wrong).size() <= wrong.size());
	}
}

static void TestWriteSoon()
{
	// The newest wish for a file is the one that is written, whatever the order they come to their turn in. Another file has nothing to do with it
	WriteSoon::Order order;
	const uint64_t first = order.Next(L"a"), other = order.Next(L"b"), second = order.Next(L"a");
	CHECK(!order.Newest(L"a", first));
	CHECK(order.Newest(L"a", second));
	CHECK(order.Newest(L"b", other));
	CHECK(!order.Newest(L"c", second));
}

static void TestShortFreeze()
{
	using Do = ShortFreeze::Do;
	struct Game
	{
		ShortFreeze f;
		uint64_t now = 100000u, last = 100000u;
		int takes = 0, tells = 0, drops = 0;
		void Look()
		{
			const Do d = f.Look(now, last);
			takes += d == Do::Take;
			tells += d == Do::Tell;
			drops += d == Do::Drop;
		}
		void Run(uint64_t ms, uint64_t every)
		{
			for (const uint64_t end = now + ms; now < end;)
			{
				now += ShortFreeze::kLook;
				if (now - last >= every)
					last = now - (now - last) % every;
				Look();
			}
		}
		void Stand(uint64_t ms) // and goes on
		{
			for (const uint64_t end = now + ms; now < end; Look())
				now += ShortFreeze::kLook;
			last = now;
			now += ShortFreeze::kLook;
			Look();
		}
	};
	Game g;
	g.Run(2000u, 16u);
	g.Stand(400u); // soon after the start: it still loads
	CHECK(g.takes == 0);
	g.Run(8000u, 16u);
	g.Stand(150u);
	CHECK(g.takes == 0 && g.tells == 0);
	g.Run(1000u, 16u);
	g.Stand(450u);
	CHECK(g.takes == 1 && g.tells == 1 && g.drops == 0 && g.f.Stood() >= 400u && g.f.Stood() <= 520u && g.f.Into() >= 200u && g.f.Into() <= 260u);
	g.Run(3000u, 16u);
	g.Stand(450u); // too soon after the one before
	CHECK(g.takes == 1);
	g.Run(12000u, 16u);
	g.Stand(30000u); // a menu
	CHECK(g.takes == 2 && g.tells == 1 && g.drops == 1);
	g.Run(20000u, 240u); // four pictures a second are how this game runs
	CHECK(g.takes == 2);
	g.Run(20000u, 16u);
	for (int i = 0; i < 30; ++i)
	{
		g.Run(12000u, 16u);
		g.Stand(300u);
	}
	CHECK(g.tells == 10); // in a run
	Game gone;
	gone.Run(10000u, 16u);
	for (int i = 0; i < 5; ++i)
	{
		gone.now += ShortFreeze::kLook;
		gone.Look();
	}
	gone.last = 0u; // the context is gone while it stands
	gone.now += ShortFreeze::kLook;
	gone.Look();
	CHECK(gone.takes == 1 && gone.tells == 0 && gone.drops == 1);
}

// A frame without its camera has the one before's, and nobody takes that for a camera that stood still
// Put together, XeFG's barriers leave every resource in the state that they did one by one whenever something is recorded, and wait for everything that was written
static void TestHeldBarriers()
{
	using namespace xefg_barriers;
	int r[4] = {};
	const uint32_t states[] = { kUnorderedAccess, kNonPixelShader, kNonPixelShader | kPixelShader };
	uint32_t seed = 1u, fewer = 0u;
	const auto next = [&](uint32_t of) { seed = seed * 1664525u + 1013904223u; return (seed >> 16) % of; };
	for (int round = 0; round < 400; ++round)
	{
		uint32_t real[4][2], sent[4][2]; // by the calls themselves, and by what went out
		for (auto& a : real) for (uint32_t& b : a) b = kUnorderedAccess;
		std::memcpy(sent, real, sizeof(sent));
		bool waited[4] = {}, wants[4] = {}; // for what was written into each
		Held held;
		uint32_t calls = 0u, out = 0u;
		const auto flush = [&] {
			if (held.Empty()) return;
			++out;
			for (size_t i = 0; i < held.Size(); ++i)
			{
				const Change& c = held.At(i);
				if (!c.resource)
				{
					for (int k = 0; k < 4; ++k) waited[k] = waited[k] || !c.access || c.access == &r[k];
					continue;
				}
				const int k = static_cast<int>(static_cast<const int*>(c.resource) - r);
				for (uint32_t part = 0u; part < 2u; ++part)
					if (c.part == ~0u || c.part == part)
					{
						CHECK(sent[k][part] == c.before); // D3D12 asks for the right state before
						sent[k][part] = c.after;
					}
				waited[k] = true;
				for (size_t j = 0; j < i; ++j) CHECK(held.At(j).resource != c.resource); // and for one change of a resource in a call
			}
			held.Clear();
		};
		for (int step = 0; step < 30; ++step)
		{
			if (next(3u) == 0u)
			{
				flush();
				for (int k = 0; k < 4; ++k)
				{
					CHECK(real[k][0] == sent[k][0] && real[k][1] == sent[k][1] && (!wants[k] || waited[k]));
					wants[k] = waited[k] = false;
				}
				continue;
			}
			Change c;
			const uint32_t k = next(4u);
			if (next(2u) == 0u)
			{
				c.access = next(4u) == 0u ? nullptr : &r[k];
				for (uint32_t a = 0u; a < 4u; ++a) wants[a] = wants[a] || !c.access || a == k;
			}
			else
			{
				c.resource = &r[k];
				c.part = real[k][0] == real[k][1] && next(3u) ? ~0u : next(2u);
				c.before = real[k][c.part == ~0u ? 0u : c.part];
				c.after = states[next(3u)];
				if (c.after == c.before) continue;
				for (uint32_t part = 0u; part < 2u; ++part)
					if (c.part == ~0u || c.part == part) real[k][part] = c.after;
				wants[k] = true;
			}
			CHECK(ShaderOnly(c));
			++calls;
			if (!held.Fits(c)) flush();
			held.Add(c);
		}
		flush();
		CHECK(std::memcmp(real, sent, sizeof(real)) == 0 && out <= calls);
		fewer += calls - out;
	}
	CHECK(fewer > 1000u);
	Held full;
	std::array<int, Held::kMost> many{};
	for (int& one : many)
	{
		const Change c{ &one, nullptr, 0u, kUnorderedAccess, kNonPixelShader };
		CHECK(full.Fits(c));
		full.Add(c);
	}
	CHECK(!full.Fits(Change{}) && full.Size() == Held::kMost);
}

// The turn of the game's camera against the motion in its picture: right, mirrored, upside down, another one's, and where a picture says nothing
static void TestCameraFit()
{
	using namespace CameraFit;
	using View = std::array<float, 16>;
	// The axes to the right, up and ahead are the columns. Around the axis up, then around the one to the right
	const auto look = [](double across, double up, bool mirrored = false, bool over = false) {
		const double cy = std::cos(across), sy = std::sin(across), cp = std::cos(up), sp = std::sin(up), r = mirrored ? -1.0 : 1.0, u = over ? -1.0 : 1.0;
		const double right[3] = { cy, 0.0, -sy }, ahead[3] = { sy * cp, sp, cy * cp }, top[3] = { -sy * sp, cp, -cy * sp };
		View v{};
		for (int i = 0; i < 3; ++i)
		{
			v[i * 4] = static_cast<float>(r * right[i]);
			v[i * 4 + 1] = static_cast<float>(u * top[i]);
			v[i * 4 + 2] = static_cast<float>(ahead[i]);
		}
		v[15] = 1.0f;
		return v;
	};
	float projection[16]{};
	projection[0] = 1.0f;
	projection[5] = 16.0f / 9.0f;
	projection[11] = 1.0f;
	constexpr float W = 1280.0f, H = 720.0f;
	// What a picture shows that turned like this, with something that is added to every vector
	const auto picture = [&](const View& before, const View& now, double walk) {
		double m[3][3];
		CHECK(Axes(before.data(), now.data(), m));
		return [=](uint32_t column, uint32_t row, float& x, float& y) {
			double tx = 0.0, ty = 0.0;
			if (!Moved(m, 0u, projection, (column + 0.5) / kColumns, (row + 0.5) / kRows, W, H, tx, ty)) return false;
			x = static_cast<float>(tx + walk * (static_cast<double>(column) - 23.5) / 24.0);
			y = static_cast<float>(ty + walk * (static_cast<double>(row) - 13.0) / 24.0);
			return true;
		};
	};
	const View a = look(0.1, 0.05), b = look(0.14, 0.02);
	// To the right, and the scene goes to the left: a pixel was further to the right before
	{
		double m[3][3], x = 0.0, y = 0.0;
		CHECK(Axes(look(0.0, 0.0).data(), look(0.05, 0.0).data(), m) && Moved(m, 0u, projection, 0.5, 0.5, W, H, x, y) && x > 25.0 && x < 40.0 && std::fabs(y) < 0.01);
		CHECK(Axes(look(0.0, 0.0).data(), look(0.0, 0.05).data(), m) && Moved(m, 0u, projection, 0.5, 0.5, W, H, x, y) && y < -25.0 && y > -40.0 && std::fabs(x) < 0.01);
	}
	CHECK(Worth(a.data(), b.data(), projection, W, H) && !Worth(a.data(), a.data(), projection, W, H) && !Worth(a.data(), View{}.data(), projection, W, H));
	const auto after = [&](const View& before, const View& now, const View& saidBefore, const View& saidNow, double walk, int pictures) {
		Trust trust;
		for (int i = 0; i < pictures; ++i)
			trust.Judge(Compare(saidBefore.data(), saidNow.data(), projection, W, H, picture(before, now, walk)));
		return trust.Is();
	};
	CHECK(after(a, b, a, b, 0.0, 1) == Camera::Unknown && after(a, b, a, b, 0.0, 2) == Camera::Fits && after(a, b, a, b, 3.0, 2) == Camera::Fits);
	for (const int how : { 1, 2, 3 })
	{
		const View saidBefore = look(0.1, 0.05, how & 1, how & 2), saidNow = look(0.14, 0.02, how & 1, how & 2);
		CHECK(after(a, b, saidBefore, saidNow, 0.0, 2) == Camera::Unknown && after(a, b, saidBefore, saidNow, 0.0, 3) == Camera::TurnedRound && after(a, b, saidBefore, saidNow, 3.0, 3) == Camera::TurnedRound);
	}
	// One that goes the other way altogether, as where the axes are rows in place of columns
	CHECK(after(a, b, look(0.0, 0.0), look(-0.03, 0.09), 0.0, 7) == Camera::Unknown && after(a, b, look(0.0, 0.0), look(-0.03, 0.09), 0.0, 8) == Camera::Another);
	// A walk straight ahead while the camera turns a little says nothing, and neither does a picture without vectors
	CHECK(after(a, look(0.11, 0.05), a, look(0.11, 0.05), 40.0, 20) == Camera::Unknown);
	CHECK(Compare(a.data(), b.data(), projection, W, H, [](uint32_t, uint32_t, float& x, float& y) { x = y = 0.0f; return true; }).places == 0u);

	// As it is stored, and when it is looked at. The rows have the vectors of the picture's part alone, with a scale of their own
	const auto half = [](float v) {
		uint32_t w;
		std::memcpy(&w, &v, 4u);
		const int e = static_cast<int>((w >> 23) & 255u) - 112;
		return static_cast<uint16_t>(((w >> 16) & 0x8000u) | (e <= 0 ? 0u : (static_cast<uint32_t>(e) << 10) | ((w >> 13) & 1023u)));
	};
	for (const bool wrong : { false, true })
	{
		CameraWatch watch;
		CameraWatch::Vectors of;
		of.format = 34u;
		of.base[0] = 16u;
		of.base[1] = 8u;
		of.size[0] = static_cast<uint32_t>(W);
		of.size[1] = static_cast<uint32_t>(H);
		of.scale[0] = 2.0f;
		of.scale[1] = -2.0f;
		of.usable = true;
		std::vector<uint8_t> rows;
		uint32_t taken = 0u, told = 0u;
		for (int frame = 0; frame < 60; ++frame)
		{
			const View before = look(0.03 * (frame - 1), 0.01 * (frame - 1)), now = look(0.03 * frame, 0.01 * frame), says = look(0.03 * frame, 0.01 * frame, wrong);
			if (watch.Due())
				told += watch.Look(rows.data(), watch.RowBytes());
			float given[16];
			std::copy(says.begin(), says.end(), given);
			if (!watch.Next(given, projection, of, frame != 0))
				continue;
			++taken;
			rows.assign(size_t{ watch.RowBytes() } * kRows, 0u);
			const auto shows = picture(before, now, 0.0);
			for (uint32_t row = 0u; row < kRows; ++row)
				for (uint32_t column = 0u; column < kColumns; ++column)
				{
					float x = 0.0f, y = 0.0f;
					shows(column, row, x, y);
					const uint16_t stored[2] = { half(x / 2.0f), half(y / -2.0f) };
					std::memcpy(rows.data() + size_t{ row } * watch.RowBytes() + size_t{ Place(column, kColumns, of.size[0]) } * 4u, stored, 4u);
				}
			CHECK(watch.Left() == 16u && watch.Top(0) == 8u + 13u && watch.Top(kRows - 1u) < 8u + of.size[1]);
		}
		CHECK(told == 2u && watch.Wrong() == wrong && watch.Is() == (wrong ? Camera::TurnedRound : Camera::Fits));
		CHECK(taken == (wrong ? 4u : 3u)); // and then seldom
	}
}

// What collecting XeFG's barriers would save: calls one after another, and changes that are taken back
static void TestBarrierCount()
{
	using namespace xefg_barriers;
	int a = 0, b = 0;
	const Change access{}, toRead{&a, nullptr, 0u, kUnorderedAccess, kNonPixelShader}, toWrite{&a, nullptr, 0u, kNonPixelShader, kUnorderedAccess}, other{&b, nullptr, 0u, kNonPixelShader, kUnorderedAccess}, toCopy{&a, nullptr, 0u, kNonPixelShader, 0x400u};
	Count c;
	c.Work();
	c.Call({access});
	c.Call({toRead});
	c.Call({toWrite}); // back again, and nothing has read it
	c.Work();
	c.Call({toRead, other});
	c.Work();
	c.Call({toCopy}); // has to stay, and a copy may follow
	c.Call({access});
	c.Work();
	CHECK(c.Kernels() == 4u && c.Calls() == 6u && c.Saved() == 2u && c.Back() == 1u && c.Fixed() == 1u);
}

static void TestLastView()
{
	const auto turned = [](float by, float (&m)[16]) { // about the upright axis
		const float c = std::cos(by), s = std::sin(by), is[16] = { c, 0.0f, s, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -s, 0.0f, c, 0.0f, 1.0f, 2.0f, 3.0f, 1.0f };
		std::memcpy(m, is, sizeof(m));
	};
	const auto empty = [](const float (&m)[16]) { return std::all_of(std::begin(m), std::end(m), [](float v) { return v == 0.0f; }); };
	LastView last;
	float none[16]{}, a[16], b[16], kept[16]{};
	CHECK(!last.Fill(none) && empty(none)); // a game that never gives it
	turned(0.10f, a);
	turned(0.14f, b);
	float same[16];
	std::memcpy(same, a, sizeof(a));
	CHECK(!last.Fill(a) && std::memcmp(a, same, sizeof(a)) == 0);
	CHECK(CurvedFrames::TurnOf(a, b).known);
	CHECK(last.Fill(kept) && !empty(kept) && kept[12] == a[12] && kept[2] == a[2] * LastView::kLonger);
	CHECK(!CurvedFrames::TurnOf(a, kept).known && !CurvedFrames::TurnOf(kept, b).known);
	float broken[16]{ std::numeric_limits<float>::quiet_NaN() };
	CHECK(last.Fill(broken) && std::memcmp(broken, kept, sizeof(kept)) == 0); // and not longer each time
	CHECK(!last.Fill(b));
	last.Reset();
	float after[16]{};
	CHECK(!last.Fill(after) && empty(after));
}

static void TestLongFrames()
{
	LongFrames f;
	double now = 1000.0;
	const auto frame = [&](double took, double own) { // three generated frames of it, which take `own` in all
		const LongFrames::Long l = f.Call(true, now, now + own / 3.0);
		f.Call(false, now + own / 3.0, now + own / 1.5);
		f.Call(false, now + own / 1.5, now + own);
		now += took;
		return l;
	};
	int told = 0;
	for (int i = 0; i < 200; ++i)
		told += frame(16.0 + i % 3, 1.0).is;
	CHECK(told == 0);
	CHECK(!frame(84.0, 61.0).is); // it isn't over before the next one begins
	const auto l = frame(17.0, 1.0);
	CHECK(l.is && std::fabs(l.tookMs - 84.0) < 0.01 && std::fabs(l.usualMs - 17.0) < 1.01 && std::fabs(l.ownMs - 61.0) < 0.01 && l.others == 0u);
	for (int i = 0; i < 3; ++i) // soon after it: counted
		frame(70.0, 1.0);
	CHECK(!frame(17.0, 1.0).is);
	for (int i = 0; i < 400; ++i)
		told += frame(17.0, 1.0).is;
	frame(120.0, 2.0);
	const auto next = frame(17.0, 1.0);
	CHECK(told == 0 && next.is && next.others == 3u && std::fabs(next.ownMs - 2.0) < 0.01);
	frame(9000.0, 1.0); // a menu: nothing to tell of, and the next scene has a pace of its own
	told = 0;
	for (int i = 0; i < 25; ++i)
		told += frame(50.0, 1.0).is;
	CHECK(told == 0);
	for (int i = 0; i < 40000; ++i) // not more than a few of them in a run
		told += frame(i % 40 == 39 ? 200.0 : 16.0, 1.0).is;
	CHECK(told > 40 && told <= 60);
}

int main()
{
	TestLongFrames();
	TestShortFreeze();
	TestKeptEntries();
	TestCoarseReuse();
	TestRootPart();
	TestWriteSoon();
	TestLastView();
	TestBarrierCount();
	TestHeldBarriers();
	TestCameraFit();
	CHECK(std::strstr(WhyNotLoaded::Text(225ul), "virus") && WhyNotLoaded::Text(225ul) == WhyNotLoaded::Text(226ul) && std::strstr(WhyNotLoaded::Text(4551ul), "Smart App Control"));
	CHECK(std::strstr(WhyNotLoaded::Text(126ul), "isn't there") && std::strstr(WhyNotLoaded::Text(1455ul), "page file") && WhyNotLoaded::Text(0ul) == WhyNotLoaded::Text(999999ul));
	{
		CHECK(xefg_time::FitsImage(16, 16, 32));
		CHECK(!xefg_time::FitsImage(16, 17, 32));
		CHECK(!xefg_time::FitsImage(32, 1, 32));
		CHECK(!xefg_time::FitsImage(0, 0, 32));
		CHECK(!xefg_time::FitsImage(0xfffffff0u, 32, 0xffffffffu));
		xefg_time::OfflineProbe yes, no, failed;
		int scans = 0;
		const bool supported = yes.Query([&] {
			++scans;
			CHECK(!yes.Query([&] { ++scans; return true; }));
			return true;
		});
		CHECK(supported);
		CHECK(yes.Query([&] { ++scans; return false; }));
		CHECK(scans == 1);
		CHECK(!no.Query([&] { ++scans; return false; }));
		CHECK(!no.Query([&] { ++scans; return true; }));
		CHECK(scans == 2);
		CHECK(!failed.Query([&]() -> bool { ++scans; throw 1; }));
		CHECK(!failed.Query([&] { ++scans; return true; }));
		CHECK(scans == 3);
	}
	{
		struct Params
		{
			int current = -1, legacy = -1;
			void Set(std::string_view name, int v)
			{
				if (name == "FrameInterpolation.SupportsInterpolationTime") current = v;
				if (name == "DLSSG.SupportsInterpolationTime") legacy = v;
			}
		} p;
		xefg_time::Publish(p, false);
		CHECK(p.current == 0 && p.legacy == 0);
		xefg_time::Publish(p, true);
		CHECK(p.current == 1 && p.legacy == 1);
		int fallbackReads = 0;
		auto resolve = [&](bool present, float value, bool legacy = true) {
			return xefg_time::Resolve([&](std::string_view key, float& out) {
				if (key == "FrameInterpolation.InterpolationTime") { out = value; return present; }
				++fallbackReads;
				out = 0.25f;
				return key == "DLSSG.InterpolationTime" && legacy;
			});
		};
		CHECK(resolve(true, 0.5f) == 0.5f);
		CHECK(resolve(true, 0.0f) == 0.0f);
		CHECK(resolve(true, 1.0f) == 0.0f);
		CHECK(resolve(true, -0.1f) == 0.0f);
		CHECK(resolve(true, std::numeric_limits<float>::quiet_NaN()) == 0.0f);
		CHECK(fallbackReads == 0);
		CHECK(resolve(false, 0.75f) == 0.25f);
		CHECK(resolve(false, 0.75f, false) == 0.0f);

		// ResolveDetailed: source attribution + explicit zero tracking
		int detailedFallbackReads = 0;
		auto resolveDetailed = [&](bool present, float value, bool legacyPresent = true, float legacyValue = 0.25f) {
			return xefg_time::ResolveDetailed([&](std::string_view key, float& out) {
				if (key == "FrameInterpolation.InterpolationTime") { out = value; return present; }
				++detailedFallbackReads;
				out = legacyValue;
				return key == "DLSSG.InterpolationTime" && legacyPresent;
			});
		};
		const auto dFrac = resolveDetailed(true, 0.5f);
		CHECK(dFrac.source == xefg_time::Source::Current && dFrac.value == 0.5f && !dFrac.explicitZero);
		const auto dZero = resolveDetailed(true, 0.0f);
		CHECK(dZero.source == xefg_time::Source::Current && dZero.value == 0.0f && dZero.explicitZero);
		const auto dOob = resolveDetailed(true, 1.0f);
		CHECK(dOob.source == xefg_time::Source::Current && dOob.value == 0.0f && !dOob.explicitZero);
		const auto dNan = resolveDetailed(true, std::numeric_limits<float>::quiet_NaN());
		CHECK(dNan.source == xefg_time::Source::Current && dNan.value == 0.0f && !dNan.explicitZero);
		CHECK(detailedFallbackReads == 0);
		const auto dLeg = resolveDetailed(false, 0.75f, true, 0.25f);
		CHECK(dLeg.source == xefg_time::Source::Legacy && dLeg.value == 0.25f && !dLeg.explicitZero);
		const auto dLegZero = resolveDetailed(false, 0.75f, true, 0.0f);
		CHECK(dLegZero.source == xefg_time::Source::Legacy && dLegZero.value == 0.0f && dLegZero.explicitZero);
		const auto dNone = resolveDetailed(false, 0.75f, false, 0.0f);
		CHECK(dNone.source == xefg_time::Source::None && dNone.value == 0.0f && !dNone.explicitZero);
		CHECK(fallbackReads == 2);
	}
	{
		using Registry = xefg_wmma::RecordingTableRegistry<unsigned>;
		Registry registry;
		void* tables[5]{};
		for (unsigned i = 0; i < 4; ++i)
		{
			CHECK(registry.Find(nullptr) == i);
			registry.entries[i].original = i + 17;
			registry.entries[i].table.store(&tables[i]);
			registry.entries[i].state.store(i == 1 ? Registry::State::Collision : Registry::State::Ready);
		}
		CHECK(registry.Find(nullptr) == 4);
		CHECK(registry.Find(&tables[4]) == 4);
		for (unsigned i = 0; i < 4; ++i)
		{
			const auto& entry = registry.entries.at(registry.Find(&tables[i]));
			CHECK(entry.original == i + 17);
			CHECK(entry.state.load() == (i == 1 ? Registry::State::Collision : Registry::State::Ready));
		}
	}
	{
		// v17r58f: D3D12GraphicsCommandList0..10 vtable method counts and interface names.
		constexpr std::array<std::size_t, 11> expectedCounts{60, 66, 67, 68, 77, 79, 80, 81, 82, 84, 86};
		for (uint32_t ver = 0; ver <= 10; ++ver)
		{
			CHECK(xefg_wmma::CommandListVtableMethodCount(ver) == expectedCounts[ver]);
			CHECK(xefg_wmma::CommandListInterfaceName(ver)[0] == 'I');
		}
		CHECK(xefg_wmma::CommandListVtableMethodCount(11) == xefg_wmma::kMaxCommandListVtableSlots);
		CHECK(xefg_wmma::CommandListVtableMethodCount(99) == 86);
		CHECK(std::string_view(xefg_wmma::CommandListInterfaceName(0)) == "ID3D12GraphicsCommandList");
		CHECK(std::string_view(xefg_wmma::CommandListInterfaceName(10)) == "ID3D12GraphicsCommandList10");
		CHECK(std::string_view(xefg_wmma::CommandListInterfaceName(42)) == "ID3D12GraphicsCommandList10");

		// Shadow vtable cache keyed by orig (find, insert, full, heap-reuse fingerprint miss, IsShadowTable).
		struct FakeOrig { void* dispatch{}; void* bind{}; void* setConstants{}; };
		using ShadowReg = xefg_wmma::RecordingTableRegistry<FakeOrig, 8, xefg_wmma::kMaxCommandListVtableSlots>;
		ShadowReg reg;
		void* origTables[9][xefg_wmma::kMaxCommandListVtableSlots]{};
		for (size_t i = 0; i < 8; ++i)
		{
			const auto slot = reg.Find(nullptr);
			CHECK(slot == i);
			auto& e = reg.entries[slot];
			e.original = {reinterpret_cast<void*>(0x1000 + i), reinterpret_cast<void*>(0x2000 + i), reinterpret_cast<void*>(0x3000 + i)};
			e.methodCount = xefg_wmma::CommandListVtableMethodCount(static_cast<uint32_t>(i));
			e.interfaceVersion = static_cast<uint32_t>(i);
			e.shadow[0] = reinterpret_cast<void*>(0x4000 + i);
			e.table.store(origTables[i], std::memory_order_release);
			e.state.store(ShadowReg::State::Ready, std::memory_order_release);
			CHECK(reg.IsShadowTable(e.shadow.data()));
		}
		// Full at 8 entries.
		CHECK(reg.Find(nullptr) == 8);
		CHECK(reg.Find(origTables[8]) == 8);
		CHECK(!reg.IsShadowTable(origTables[0]));
		CHECK(!reg.IsShadowTable(nullptr));

		// FindReady matches exact orig + fingerprint, and misses when a reused heap vtable changes methods.
		const auto hit = reg.FindReady(origTables[3], [](const ShadowReg::Entry& e) {
			return e.original.dispatch == reinterpret_cast<void*>(0x1003);
		});
		CHECK(hit == 3);
		const auto stale = reg.FindReady(origTables[3], [](const ShadowReg::Entry& e) {
			return e.original.dispatch == reinterpret_cast<void*>(0x9999);
		});
		CHECK(stale == 8);

		// ScopedVptrSwap: swaps vptr on entry and always restores on normal exit, early error return, or exception.
		struct FakeComObject { void** vptr; };
		FakeComObject obj{origTables[0]};
		void** shadowPtr = reg.entries[0].shadow.data();
		{
			xefg_wmma::ScopedVptrSwap guard(&obj, shadowPtr);
			CHECK(guard.Active());
			CHECK(obj.vptr == shadowPtr);
		}
		CHECK(obj.vptr == origTables[0]);

		// Early error return path restores vptr.
		auto earlyReturnCheck = [&]() -> int {
			xefg_wmma::ScopedVptrSwap guard(&obj, shadowPtr);
			CHECK(obj.vptr == shadowPtr);
			return -1;
		};
		CHECK(earlyReturnCheck() == -1);
		CHECK(obj.vptr == origTables[0]);

		// Exception path restores vptr.
		bool caught = false;
		try
		{
			xefg_wmma::ScopedVptrSwap guard(&obj, shadowPtr);
			CHECK(obj.vptr == shadowPtr);
			throw 42;
		}
		catch (int v)
		{
			caught = (v == 42);
		}
		CHECK(caught);
		CHECK(obj.vptr == origTables[0]);

		// Null object or null shadow table is a safe no-op.
		{
			xefg_wmma::ScopedVptrSwap noop1(nullptr, shadowPtr);
			xefg_wmma::ScopedVptrSwap noop2(&obj, nullptr);
			CHECK(!noop1.Active());
			CHECK(!noop2.Active());
			CHECK(obj.vptr == origTables[0]);
		}
	}

	// Color copies must not reinterpret BGRA as RGBA or packed HDR as FP16.
	CHECK(VulkanPolicy::CopyCompatible(37, 43));
	CHECK(VulkanPolicy::CopyCompatible(50, 44));
	CHECK(VulkanPolicy::CopyCompatible(97, 97));
	CHECK(!VulkanPolicy::CopyCompatible(37, 44));
	CHECK(!VulkanPolicy::CopyCompatible(64, 97));
	CHECK(!VulkanPolicy::CopyCompatible(0, 0));
	CHECK(!VulkanPolicy::CopyCompatible(126, 126));
	CHECK(VulkanPolicy::SampledAspect(1));
	CHECK(VulkanPolicy::SampledAspect(2));
	CHECK(!VulkanPolicy::SampledAspect(0));
	CHECK(!VulkanPolicy::SampledAspect(4));
	CHECK(!VulkanPolicy::SampledAspect(6));
	// ---- batches
	CHECK(VulkanPolicy::MaxGenerated == 5);

	// index 1 always starts one, so does the very first call whatever its index
	CHECK(VulkanPolicy::NewBatch(1, 0, 5, 5, 10));
	CHECK(VulkanPolicy::NewBatch(1, 5, 5, 5, 10));
	CHECK(VulkanPolicy::NewBatch(3, 0, 5, 0, 0));
	CHECK(VulkanPolicy::NewBatch(2, 1, 1, 1, 0));
	// the next index of the same batch doesn't
	CHECK(!VulkanPolicy::NewBatch(2, 1, 5, 5, 10));
	CHECK(!VulkanPolicy::NewBatch(5, 4, 5, 5, 1));
	CHECK(!VulkanPolicy::NewBatch(3, 1, 5, 5, 1)); // a skipped index within the batch is still its batch
	// an index that doesn't go on from the last one, or another count, does
	CHECK(VulkanPolicy::NewBatch(2, 2, 5, 5, 10));
	CHECK(VulkanPolicy::NewBatch(2, 4, 5, 5, 10));
	CHECK(VulkanPolicy::NewBatch(2, 1, 3, 5, 10));
	CHECK(VulkanPolicy::NewBatch(2, 1, 5, 3, 10));

	// ---- which outputs an evaluation records
	const OutputRange none{};
	CHECK(VulkanPolicy::ExecuteRange(true, 0, 5, false) == none);
	CHECK(VulkanPolicy::ExecuteRange(true, 6, 5, false) == none);
	CHECK(VulkanPolicy::ExecuteRange(false, 0, 5, false) == none);
	CHECK(VulkanPolicy::ExecuteRange(true, 1, 0, false) == none);

	// the batch's first evaluation records the pair's shared work with output 0 and every output up to its own index
	CHECK((VulkanPolicy::ExecuteRange(true, 1, 5, false) == OutputRange{ true, 0, 1, 1 }));
	CHECK((VulkanPolicy::ExecuteRange(true, 3, 5, false) == OutputRange{ true, 0, 3, 3 })); // a skipped index 1
	CHECK((VulkanPolicy::ExecuteRange(true, 5, 5, false) == OutputRange{ true, 0, 5, 5 }));
	// each later one only its own
	CHECK((VulkanPolicy::ExecuteRange(false, 2, 5, false) == OutputRange{ true, 1, 1, 2 }));
	CHECK((VulkanPolicy::ExecuteRange(false, 5, 5, false) == OutputRange{ true, 4, 1, 5 }));
	// the whole batch at once
	CHECK((VulkanPolicy::ExecuteRange(true, 1, 5, true) == OutputRange{ true, 0, 0, 5 }));
	CHECK((VulkanPolicy::ExecuteRange(true, 4, 5, true) == OutputRange{ true, 0, 0, 5 }));
	CHECK(VulkanPolicy::ExecuteRange(false, 2, 5, true) == none);

	// every output of a 6x batch is recorded exactly once, in order, whichever index the batch starts at
	for (uint32_t count = 1; count <= VulkanPolicy::MaxGenerated; ++count)
	{
		for (uint32_t first = 1; first <= count; ++first)
		{
			uint32_t through = 0;
			bool ok = true;

			for (uint32_t index = first; index <= count; ++index)
			{
				const auto range = VulkanPolicy::ExecuteRange(index == first, index, count, false);
				ok &= range.record && range.through == index;
				// the part of the batch recorded so far plus this call's frames is what is ready
				ok &= range.first + range.count == index;
				ok &= range.first == (index == first ? 0u : index - 1);
				ok &= range.first <= through;
				through = range.through;
			}

			CHECK(ok && through == count);
		}
	}

	// ---- DLSSG.MultiFrameCount and DLSSG.MultiFrameIndex
	CHECK(VulkanPolicy::ClampCount(0) == 1);
	CHECK(VulkanPolicy::ClampCount(1) == 1);
	CHECK(VulkanPolicy::ClampCount(3) == 3);
	CHECK(VulkanPolicy::ClampCount(5) == 5);
	CHECK(VulkanPolicy::ClampCount(6) == 5);
	CHECK(VulkanPolicy::ClampCount(0xFFFFFFFFu) == 5);
	CHECK(VulkanPolicy::ClampIndex(0, 5) == 1);
	CHECK(VulkanPolicy::ClampIndex(3, 5) == 3);
	CHECK(VulkanPolicy::ClampIndex(7, 5) == 5);
	CHECK(VulkanPolicy::ClampIndex(2, 1) == 1);

	// ---- the motion vector scale: the game's (a pixel scale of its extent) carried to the size they are resampled to
	{
		auto [x, y] = VulkanPolicy::MotionScale(1.0f, 1.0f, 1920, 1080, 1920, 1080);
		CHECK(Near(x, 1.0f) && Near(y, 1.0f));
		std::tie(x, y) = VulkanPolicy::MotionScale(1.0f, 1.0f, 960, 540, 1920, 1080);
		CHECK(Near(x, 2.0f) && Near(y, 2.0f));
		std::tie(x, y) = VulkanPolicy::MotionScale(1920.0f, 1080.0f, 1920, 1080, 1280, 720);
		CHECK(Near(x, 1280.0f) && Near(y, 720.0f));
		std::tie(x, y) = VulkanPolicy::MotionScale(-1.0f, 0.5f, 100, 200, 300, 100);
		CHECK(Near(x, -3.0f) && Near(y, 0.25f));
		// an empty extent keeps the scale
		std::tie(x, y) = VulkanPolicy::MotionScale(2.0f, 3.0f, 0, 0, 1920, 1080);
		CHECK(Near(x, 2.0f) && Near(y, 3.0f));
		std::tie(x, y) = VulkanPolicy::MotionScale(2.0f, 3.0f, 0, 10, 1920, 20);
		CHECK(Near(x, 2.0f) && Near(y, 6.0f));
	}

	// ---- the projection: left handed, row major
	{
		float m[16];
		const float half = std::tan(0.5f * 1.0471976f);

		// nothing known: 60 degrees, near 0.1, far 10000, 16:9
		VulkanPolicy::Projection(16.0f / 9.0f, 0, 0, 0, false, m);
		CHECK(Near(m[5], 1.0f / half));
		CHECK(Near(m[0], m[5] / (16.0f / 9.0f)));
		CHECK(Near(m[10], 10000.0f / (10000.0f - 0.1f)));
		CHECK(Near(m[14], -0.1f * m[10]));
		CHECK(m[11] == 1.0f && m[15] == 0.0f);
		for (int i : { 1, 2, 3, 4, 6, 7, 8, 9, 12, 13 })
			CHECK(m[i] == 0.0f);

		// given: 90 degrees, near 1, far 101
		VulkanPolicy::Projection(2.0f, 1.0f, 101.0f, 1.5707964f, false, m);
		CHECK(Near(m[5], 1.0f, 1e-4f) && Near(m[0], 0.5f, 1e-4f));
		CHECK(Near(m[10], 1.01f, 1e-4f) && Near(m[14], -1.01f, 1e-4f));

		// inverted depth swaps them
		VulkanPolicy::Projection(2.0f, 1.0f, 101.0f, 1.5707964f, true, m);
		CHECK(Near(m[10], -0.01f, 1e-4f));
		CHECK(Near(m[14], -101.0f * m[10], 1e-3f));

		// an infinite far plane is taken to its limit, so is an infinite near plane (inverted)
		const float infinity = std::numeric_limits<float>::infinity();
		VulkanPolicy::Projection(1.0f, 0.5f, infinity, 1.0f, false, m);
		CHECK(Near(m[10], 1.0f) && Near(m[14], -0.5f));
		VulkanPolicy::Projection(1.0f, 0.5f, infinity, 1.0f, true, m);
		CHECK(Near(m[10], 0.0f) && Near(m[14], 0.5f));

		// out of range values are not taken
		VulkanPolicy::Projection(1.0f, 1.0f, 1.0f, 1.0f, false, m); // near == far
		CHECK(Near(m[10], 10000.0f / (10000.0f - 0.1f)));
		VulkanPolicy::Projection(1.0f, 1.0f, 100.0f, 3.2f, false, m); // field of view over 180 degrees
		CHECK(Near(m[5], 1.0f / half));
		VulkanPolicy::Projection(0.0f, 0, 0, 0, false, m); // no aspect ratio
		CHECK(Near(m[0], m[5]));
	}

	// ---- formats: the registry values the header spells out
	namespace Vk = VulkanPolicy::Vk;
	namespace Dxgi = VulkanPolicy::Dxgi;
	CHECK(Vk::R8G8B8A8Unorm == 37 && Vk::R8G8B8A8Srgb == 43 && Vk::B8G8R8A8Unorm == 44 && Vk::B8G8R8A8Srgb == 50);
	CHECK(Vk::A2B10G10R10UnormPack32 == 64 && Vk::R16G16Sfloat == 83 && Vk::R16G16B16A16Sfloat == 97);
	CHECK(Vk::R32G32Sfloat == 103 && Vk::R32G32B32A32Sfloat == 109 && Vk::B10G11R11UfloatPack32 == 122);
	CHECK(Dxgi::Unknown == 0 && Dxgi::R16G16B16A16Float == 10 && Dxgi::R32G32Float == 16 && Dxgi::R10G10B10A2Unorm == 24);
	CHECK(Dxgi::R11G11B10Float == 26 && Dxgi::R8G8B8A8Unorm == 28 && Dxgi::R16G16Float == 34 && Dxgi::R32Float == 41);
	CHECK(Dxgi::B8G8R8A8Unorm == 87);

	// the colors XeFG takes as a back buffer, an sRGB one as its UNORM twin
	struct Row
	{
		uint32_t vk;
		uint32_t dxgi;
		bool srgb;
	};

	for (const Row& row : { Row{ 37, 28, false }, Row{ 43, 28, true }, Row{ 44, 87, false }, Row{ 50, 87, true },
		     Row{ 64, 24, false }, Row{ 97, 10, false }, Row{ 122, 26, false } })
	{
		const auto color = VulkanPolicy::ColorFormat(row.vk);
		CHECK(color.dxgi == row.dxgi && color.srgb == row.srgb);
	}

	// every other format is one XeFG's swap chain doesn't take
	{
		std::set<uint32_t> taken{ 37, 43, 44, 50, 64, 97, 122 };
		bool ok = true;

		for (uint32_t format = 0; format < 300; ++format)
		{
			if (!taken.count(format))
				ok &= VulkanPolicy::ColorFormat(format).dxgi == Dxgi::Unknown && !VulkanPolicy::ColorFormat(format).srgb;
		}

		CHECK(ok);
	}

	// the motion vectors: two 32-bit floats when the game's are, else two 16-bit ones, each with its copy shader
	CHECK(VulkanPolicy::MotionFormat(Vk::R32G32Sfloat) == Dxgi::R32G32Float);
	CHECK(VulkanPolicy::MotionFormat(Vk::R32G32B32A32Sfloat) == Dxgi::R32G32Float);
	CHECK(VulkanPolicy::MotionFormat(Vk::R16G16Sfloat) == Dxgi::R16G16Float);
	CHECK(VulkanPolicy::MotionFormat(Vk::R16G16B16A16Sfloat) == Dxgi::R16G16Float);
	CHECK(VulkanPolicy::MotionFormat(0) == Dxgi::R16G16Float);
	CHECK(VulkanPolicy::MotionCopyShader(Dxgi::R16G16Float) == 1);
	CHECK(VulkanPolicy::MotionCopyShader(Dxgi::R32G32Float) == 2);

	// ---- the reasons
	{
		const char* codes[] = { "not_initialized", "pending", "hooks_off", "hooks_failed", "no_hooks", "no_loader",
			"device_not_prepared", "instance_api_version", "instance_unknown", "instance_functions", "device_api_version",
			"subgroup_operations", "device_features", "push_descriptor", "no_graphics_family", "intel_adapter",
			"device_functions", "prepare_exception", "no_xefg", "no_vulkan_models", "xvk_device", "copy_pipelines" };
		std::set<std::string> texts;

		for (const char* code : codes)
		{
			const auto text = VulkanPolicy::Describe(code);
			CHECK(!text.empty() && text != code);
			CHECK(text.find(' ') != std::string::npos); // a sentence, not a code
			CHECK(text.front() != ' ' && text.back() != ' ' && text.back() != '.');
			CHECK(texts.insert(text).second); // every code has its own text
		}

		CHECK(VulkanPolicy::Describe("xefg_resolve") == "XeFG's internal entry points couldn't be used (resolve)");
		CHECK(VulkanPolicy::Describe("something_else") == "something_else");
		CHECK(VulkanPolicy::Describe("") == "");
		CHECK(VulkanPolicy::Describe("xefg").empty() == false && VulkanPolicy::Describe("xefg") == "xefg");
	}

	// ---- the tensor-core route: its switches, its layer mask, when it replaces the layers, what its reasons mean
	{
		using VulkanPolicy::WithoutImplicitLayers;
		CHECK(WithoutImplicitLayers(L"") == L"~implicit~" && WithoutImplicitLayers(L"  ") == L"~implicit~");
		CHECK(WithoutImplicitLayers(L"VK_LAYER_one*") == L"VK_LAYER_one*,~implicit~");
		CHECK(WithoutImplicitLayers(L"VK_LAYER_one*,~implicit~") == L"VK_LAYER_one*,~implicit~");
		using VulkanPolicy::IsOffWord;
		using VulkanPolicy::IsOnWord;

		// XEFG_TENSOR_CORES: 0, off and false turn it off in any case, nothing else does
		for (const wchar_t* word : { L"0", L"off", L"OFF", L"Off", L"false", L"FALSE", L"fAlSe" })
			CHECK(IsOffWord(word) && !IsOnWord(word));

		// cmd's `set NAME=0 && %command%` leaves "0 " in the environment: blanks around the word still count
		for (const wchar_t* word : { L"0 ", L" 0", L"\t0", L"off ", L" off", L"  FALSE\t", L"\t off \t" })
			CHECK(IsOffWord(word) && !IsOnWord(word));

		for (const wchar_t* word : { L"", L" ", L"\t", L"1", L"on", L"true", L"no", L"disabled", L"of", L"offf", L"o ff",
			     L"0 0", L"00", L"-0", L"fals", L"\"0\"", L"0\r", L"0\n" })
			CHECK(!IsOffWord(word));

		// XEFG_TENSOR_CORES_VULKAN_BARRIERS: 1, on and true turn it on
		for (const wchar_t* word : { L"1", L"on", L"ON", L"On", L"true", L"TRUE", L"tRuE", L" 1", L"1 ", L"\ton\t" })
			CHECK(IsOnWord(word) && !IsOffWord(word));

		for (const wchar_t* word : { L"", L" ", L"0", L"off", L"yes", L"y", L"enabled", L"11", L"1 1", L"tru", L"truee" })
			CHECK(!IsOnWord(word));

		// XEFG_TENSOR_CORES_MASK: hexadecimal, a bit per layer of the table of 17, anything else is every layer
		constexpr uint32_t all = (1u << 17) - 1;
		using VulkanPolicy::ParseLayerMask;

		CHECK(all == 0x1FFFF);
		CHECK(ParseLayerMask(L"", all) == all);
		CHECK(ParseLayerMask(L"   ", all) == all);
		CHECK(ParseLayerMask(L"1ffff", all) == all);
		CHECK(ParseLayerMask(L"1FFFF", all) == all);
		CHECK(ParseLayerMask(L"0x1ffff", all) == all);
		CHECK(ParseLayerMask(L"0X1FfFf", all) == all);
		CHECK(ParseLayerMask(L"0", all) == 0); // no layer at all, the route stays installed and launches nothing
		CHECK(ParseLayerMask(L"0x0", all) == 0);
		CHECK(ParseLayerMask(L"1", all) == 1);
		CHECK(ParseLayerMask(L"3", all) == 3);
		CHECK(ParseLayerMask(L"a", all) == 10);
		CHECK(ParseLayerMask(L"0x10", all) == 0x10);
		CHECK(ParseLayerMask(L"00000007", all) == 7);
		CHECK(ParseLayerMask(L"  0x10\t", all) == 0x10);
		CHECK(ParseLayerMask(L"\t1000 ", all) == 0x1000);
		CHECK(ParseLayerMask(L"10000", all) == 0x10000); // the 17th layer is the last
		CHECK(ParseLayerMask(L"20000", all) == all);     // a bit past the table
		CHECK(ParseLayerMask(L"ffffffff", all) == all);
		CHECK(ParseLayerMask(L"123456789", all) == all); // longer than 8 digits, even with leading zeros it is too long
		CHECK(ParseLayerMask(L"000000001", all) == all);
		CHECK(ParseLayerMask(L"0x", all) == all);
		CHECK(ParseLayerMask(L"x1", all) == all);
		CHECK(ParseLayerMask(L"zz", all) == all);
		CHECK(ParseLayerMask(L"12 34", all) == all);
		CHECK(ParseLayerMask(L"-1", all) == all);
		CHECK(ParseLayerMask(L"+1", all) == all);
		CHECK(ParseLayerMask(L"1.0", all) == all);
		CHECK(ParseLayerMask(L"0b11", all) == 0xB11); // b is a hexadecimal digit, not a base prefix
		CHECK(ParseLayerMask(L"ff", 0x7F) == 0x7F);    // `all` is the table's size, not 17 bits
		CHECK(ParseLayerMask(L"80", 0x7F) == 0x7F);
		CHECK(ParseLayerMask(L"7f", 0x7F) == 0x7F);
		CHECK(ParseLayerMask(L"7e", 0x7F) == 0x7E);

		// which network paths put the ported model's layers on the tensor cores: the CUDA path, and XMX (native) which is
		// that on a GPU without XeFG's own XMX network, as every Vulkan GPU is. Not XMX Port, not DP4a's own model
		using VulkanPolicy::UseTensorCores;
		CHECK(UseTensorCores(true, true, false));   // CUDA
		CHECK(UseTensorCores(true, false, true));   // XMX (native)
		CHECK(UseTensorCores(true, true, true));
		CHECK(!UseTensorCores(true, false, false)); // XMX Port
		CHECK(!UseTensorCores(false, true, false)); // XeFG's own DP4a model has none of the layers
		CHECK(!UseTensorCores(false, false, true));
		CHECK(!UseTensorCores(false, true, true));
		CHECK(!UseTensorCores(false, false, false));

		// the reasons, the codes of MFG-Unlocker's xvk_tensor.cpp and the ones this dll gives
		const char* codes[] = { "environment_off", "no_port", "no_fatbin", "unvalidated_v0_combination", "already_attempted",
			"no_extensions", "device_inputs", "instance_functions", "not_nvidia", "adapter_luid", "compute_capability_unknown",
			"architecture_unsupported", "texturing_spec_old", "device_functions", "kernel_missing", "module_bytes",
			"module_create", "module_create_fault", "function_create", "function_create_fault", "exception", "driver_fault" };
		std::set<std::string> texts;

		for (const char* code : codes)
		{
			const auto text = VulkanPolicy::DescribeTensor(code);
			CHECK(!text.empty() && text != code);
			CHECK(text.find(' ') != std::string::npos); // a sentence, not a code
			CHECK(text.front() != ' ' && text.back() != ' ' && text.back() != '.');
			CHECK(texts.insert(text).second); // every code has its own text
		}

		CHECK(VulkanPolicy::DescribeTensor("environment_off") == "XEFG_TENSOR_CORES is off in the environment");
		CHECK(VulkanPolicy::DescribeTensor("not_nvidia") == "the GPU isn't an NVIDIA one");
		CHECK(VulkanPolicy::DescribeTensor("not_attempted") == "not_attempted"); // no device yet: nothing to say
		CHECK(VulkanPolicy::DescribeTensor("something_else") == "something_else");
		CHECK(VulkanPolicy::DescribeTensor("") == "");
		CHECK(VulkanPolicy::DescribeTensor("dispatch_shape") == "dispatch_shape"); // a layer's, not the route's
	}

	// ---- ACO's kernels: what a game's device has to have, and that the menu leaves them out on other cards whether they are on or not
	{
		using VulkanPolicy::AcoOnVulkan;
		const auto is = [](const VulkanPolicy::AcoOnVulkanInput& in, bool wanted, std::string_view code) { return AcoOnVulkan(in, wanted) == code; };
		VulkanPolicy::AcoOnVulkanInput in;
		CHECK(is(in, true, "driver") && is(in, false, "driver"));
		in.amdDriver = true;
		CHECK(is(in, true, "card") && is(in, false, "card"));
		in.matrixCard = true;
		CHECK(is(in, false, "option_off") && is(in, true, "address"));
		in.address = true;
		CHECK(is(in, true, "extension"));
		in.extensions = true;
		CHECK(is(in, true, "wave32"));
		in.wave32 = true;
		CHECK(is(in, true, "") && is(in, false, "option_off"));
		in.gameOwns = true;
		CHECK(is(in, true, "game"));
		VulkanPolicy::AcoOnVulkanInput test;
		test.test = true;
		CHECK(is(test, true, "address") && is(test, false, "option_off"));
		test.address = true;
		CHECK(is(test, true, ""));
		for (const char* code : { "option_off", "driver", "card", "extension", "address", "wave32", "game", "refused", "memory", "layout", "descriptors", "push_constants" })
		{
			const auto text = VulkanPolicy::DescribeAcoOnVulkan(code);
			CHECK(text.find(' ') != std::string_view::npos && text.back() != '.');
		}
	}

	// ---- the VK_KHR_cooperative_matrix route: when it replaces the layers and what its reasons mean
	{
		using VulkanPolicy::UseCoopMatrix;
		using VulkanPolicy::IsAmdRdna4Device;
		CHECK(!UseCoopMatrix(true, true, false, false));        // XMX Port stays on pure SPIR-V
		// AMD RDNA 2 must not use driver-emulated VK_KHR_cooperative_matrix
		CHECK(!VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73FFu, "AMD Radeon RX 6600"));
		CHECK(!VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73DFu, "AMD Radeon RX 6700 XT"));
		CHECK(!VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73BFu, "AMD Radeon RX 6900 XT"));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x747Eu, "AMD Radeon RX 7800 XT"));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x7550u, "AMD Radeon RX 9070 XT"));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x8086u, 0xE20Bu, "Intel(R) Arc(TM) B580 Graphics"));
		CHECK(UseCoopMatrix(true, false, true, false));         // XMX (native)
		CHECK(UseCoopMatrix(true, false, false, true));         // CUDA fallback on AMD/Intel
		CHECK(UseCoopMatrix(true, false, false, false, true));  // WMMA model path
		CHECK(!UseCoopMatrix(true, false, false, false, false));
		CHECK(!UseCoopMatrix(false, false, false, false, true));// DP4a model ignores WMMA
		CHECK(!UseCoopMatrix(false, true, false, false));       // DP4a model
		CHECK(IsAmdRdna4Device(0x1002, 0x7550, "AMD Radeon RX 9070 XT"));
		CHECK(!IsAmdRdna4Device(0x1002, 0x744C, "AMD Radeon RX 7900 XTX"));
		CHECK(!IsAmdRdna4Device(0x10DE, 0x7550, "NVIDIA GeForce RTX 5060"));
		// Where AMD's driver unrolls no loop: one game, on RDNA 4, and only that driver
		CHECK(VulkanPolicy::DriverKeepsLoops(1u, true, L"D:\\Games\\RDR2.exe") && VulkanPolicy::DriverKeepsLoops(2u, true, L"rdr2.EXE"));
		CHECK(!VulkanPolicy::DriverKeepsLoops(3u, true, L"RDR2.exe") && !VulkanPolicy::DriverKeepsLoops(1u, false, L"RDR2.exe"));
		CHECK(!VulkanPolicy::DriverKeepsLoops(1u, true, L"D:\\RDR2.exe\\Game.exe") && !VulkanPolicy::DriverKeepsLoops(1u, true, L"PlayRDR2.exe"));
		CHECK(!VulkanPolicy::DriverKeepsLoops(1u, true, L"") && !VulkanPolicy::DriverKeepsLoops(1u, true, L"RDR2.exe", L"0") && VulkanPolicy::DriverKeepsLoops(3u, false, L"", L"1"));
		// A card is its driver's, whatever a layer says it is. Of a driver that says nothing about that, it's what it says
		for (const uint32_t driver : { 1u, 2u, 3u })
			CHECK(VulkanPolicy::DriverVendor(driver, 0x10DEu) == 0x1002u && VulkanPolicy::DriverVendor(driver, 0x1002u) == 0x1002u);
		for (const uint32_t driver : { 5u, 6u })
			CHECK(VulkanPolicy::DriverVendor(driver, 0x10DEu) == 0x8086u);
		for (const uint32_t driver : { 0u, 4u, 13u, 23u }) // none, NVIDIA's, lavapipe and NVK
			CHECK(VulkanPolicy::DriverVendor(driver, 0x10DEu) == 0x10DEu && VulkanPolicy::DriverVendor(driver, 0x10005u) == 0x10005u);

		const char* coopCodes[] = { "environment_off", "no_port", "already_attempted", "no_extensions", "device_inputs",
			"instance_functions", "device_functions", "no_int8_tile", "layout_create", "shader_dir_missing", "exception",
			"driver_fault" };
		std::set<std::string> coopTexts;

		for (const char* code : coopCodes)
		{
			const auto text = VulkanPolicy::DescribeCoopMatrix(code);
			CHECK(!text.empty() && text != code);
			CHECK(text.find(' ') != std::string::npos);
			CHECK(text.front() != ' ' && text.back() != ' ' && text.back() != '.');
			CHECK(coopTexts.insert(text).second);
		}
	}


	// ---- recorded-mode Vulkan PresentPacer: burst smoothing, V-Sync FIFO bypass, late-frame no-debt, pause reset
	{
		VulkanPolicy::PresentPacer pacer;
		constexpr uint64_t ms = 1'000'000ull;

		// Before two batches establish cadence, never stall
		pacer.OnBatchStart(100 * ms, 3);
		CHECK(pacer.ComputePresentWaitNs(101 * ms, false) == 0);

		// Second batch arrives 20 ms later (50 base FPS, 4x FG -> 200 FPS, target step = 20ms * 0.92 / 4 = 4.60 ms)
		pacer.OnBatchStart(120 * ms, 3);
		// G1 arrives on time at 120 ms (19 ms since last present at 101 ms -> no wait)
		CHECK(pacer.ComputePresentWaitNs(120 * ms, false) == 0);
		// G2 bursts 0.2 ms later -> should wait ~4.40 ms
		const uint64_t waitG2 = pacer.ComputePresentWaitNs(120 * ms + 200'000ull, false);
		CHECK(waitG2 == 4'400'000ull);
		// G3 bursts 0.2 ms after G2's paced time -> should wait ~4.40 ms
		const uint64_t waitG3 = pacer.ComputePresentWaitNs(124'600'000ull + 200'000ull, false);
		CHECK(waitG3 == 4'400'000ull);
		// Real frame arrives late (10 ms after G3) -> must NOT wait or accumulate debt
		CHECK(pacer.ComputePresentWaitNs(140 * ms, false) == 0);

		// RDR2 Vulkan regression: steady 50 FPS (20 ms) 3x FG hit by a 36 ms hitch followed by a 10 ms catch-up frame
		// must NOT inflate emaBatchNs or cascade waits into subsequent batches.
		VulkanPolicy::PresentPacer rdr2;
		uint64_t t = 1000 * ms;
		for (int i = 0; i < 6; ++i)
		{
			rdr2.OnBatchStart(t, 2);
			(void)rdr2.ComputePresentWaitNs(t, false);
			(void)rdr2.ComputePresentWaitNs(t + 6 * ms, false);
			(void)rdr2.ComputePresentWaitNs(t + 12 * ms, false);
			t += 20 * ms;
		}
		const uint64_t steadyStep = rdr2.targetStepNs;
		CHECK(steadyStep == (20 * ms * 92ull) / (3ull * 100ull));

		// Single 36 ms asset-streaming hitch -> drains immediately (0 wait) and preserves steady cadence
		t += 16 * ms; // total delta = 36 ms
		rdr2.OnBatchStart(t, 2);
		CHECK(rdr2.ComputePresentWaitNs(t, false) == 0);
		CHECK(rdr2.ComputePresentWaitNs(t + 200'000ull, false) == 0);
		CHECK(rdr2.ComputePresentWaitNs(t + 400'000ull, false) == 0);
		CHECK(rdr2.targetStepNs == steadyStep);

		// Catch-up frame arrives 10 ms later -> G1 must NOT block behind stale debt, and step stays bounded <= steadyStep
		t += 10 * ms;
		rdr2.OnBatchStart(t, 2);
		CHECK(rdr2.targetStepNs <= steadyStep);
		CHECK(rdr2.ComputePresentWaitNs(t, false) == 0);

		// V-Sync FIFO active -> always returns 0
		pacer.OnBatchStart(140 * ms, 3);
		CHECK(pacer.ComputePresentWaitNs(140 * ms + 100'000ull, true) == 0);

		// Pause disengages pacer immediately
		pacer.OnPaused();
		CHECK(pacer.ComputePresentWaitNs(141 * ms, false) == 0);

		// Inactivity beyond 250 ms auto-disengages
		pacer.OnBatchStart(200 * ms, 1);
		pacer.OnBatchStart(220 * ms, 1);
		CHECK(pacer.ComputePresentWaitNs(500 * ms, false) == 0);

		// Adaptive GPU-Bound Burst Release hysteresis (f5low-kit DriverPacing=2 / FlipBurst=1):
		// Sustained queue pressure for >= 2s engages gpuBoundBurst; smooth cadence for >= 2s releases it.
		VulkanPolicy::PresentPacer burst{};
		uint64_t bt = 1'000'000'000ull;
		for (int i = 0; i < 4; ++i)
		{
			burst.OnBatchStart(bt, 2);
			burst.ComputePresentWaitNs(bt, false);
			burst.ComputePresentWaitNs(bt + 6 * ms, false);
			burst.ComputePresentWaitNs(bt + 12 * ms, false);
			bt += 20 * ms;
		}
		CHECK(!burst.gpuBoundBurst);

		// Sustain incomplete batches (queue pressure) for > 2 seconds (110 batches * 20 ms = 2.2 s)
		for (int i = 0; i < 110; ++i)
		{
			burst.OnBatchStart(bt, 2);
			burst.ComputePresentWaitNs(bt, false); // only 1 of 3 presents completed -> prevIncomplete
			bt += 20 * ms;
		}
		CHECK(burst.gpuBoundBurst);
		CHECK(burst.ComputePresentWaitNs(bt + 100'000ull, false) == 0);

		// Restore smooth complete batches for > 2 seconds (110 batches * 20 ms = 2.2 s) -> burst releases
		for (int i = 0; i < 110; ++i)
		{
			burst.OnBatchStart(bt, 2);
			burst.ComputePresentWaitNs(bt, false);
			burst.ComputePresentWaitNs(bt + 6 * ms, false);
			burst.ComputePresentWaitNs(bt + 12 * ms, false);
			bt += 20 * ms;
		}
		CHECK(!burst.gpuBoundBurst);

		// RDR2 Vulkan 6x MFG (5 generated + 1 real = 6 frames) pipelined pacing regression:
		// Render thread starts the next batch while 1 present of the previous batch is still in flight (5/6 done)
		// and G1 arrives 6 ms after OnBatchStart. Pacer must NOT falsely trip gpuBoundBurst and must space G2..G5 evenly.
		VulkanPolicy::PresentPacer mfg6{};
		uint64_t mt = 2'000'000'000ull;
		for (int i = 0; i < 120; ++i)
		{
			mfg6.OnBatchStart(mt, 5);
			uint64_t p0 = mt + 6 * ms; // G1 arrives 6 ms after render-thread OnBatchStart
			(void)mfg6.ComputePresentWaitNs(p0, false);
			uint64_t cur = p0;
			for (int g = 1; g < 5; ++g) // 5 of 6 presents complete before next OnBatchStart (normal pipelining)
			{
				const uint64_t w = mfg6.ComputePresentWaitNs(cur + 200'000ull, false);
				if (i >= 5)
					CHECK(w > 2'000'000ull); // must pace smoothly (~3.5-4.3 ms), never burst at 0
				cur += 200'000ull + w;
			}
			mt += 26 * ms; // ~38.5 base FPS -> ~230 FPS at 6x MFG
		}
		CHECK(!mfg6.gpuBoundBurst);
		CHECK(!mfg6.skipBatch);

		// Post-Hitch Median Window Protection: back-to-back hitch spikes must not pollute recentDeltas or inflate emaBatchNs
		VulkanPolicy::PresentPacer hp{};
		uint64_t ht = 3'000'000'000ull;
		for (int i = 0; i < 6; ++i)
		{
			hp.OnBatchStart(ht, 2);
			ht += 16 * ms;
		}
		const uint64_t steadyEma = hp.emaBatchNs;
		// Two consecutive 45 ms hitches (> 130% of 16 ms)
		hp.OnBatchStart(ht + 29 * ms, 2); ht += 45 * ms;
		CHECK(hp.skipBatch);
		hp.OnBatchStart(ht, 2); ht += 45 * ms;
		CHECK(hp.skipBatch);
		// Returning to steady 16 ms must stay at steadyEma (not dragged upward by hitch spikes)
		hp.OnBatchStart(ht, 2); ht += 16 * ms;
		hp.OnBatchStart(ht, 2); ht += 16 * ms;
		CHECK(hp.emaBatchNs == steadyEma);

		// Selective X3+ Source Cadence Alternation Smoothing: stays off on steady X3+ and on X2,
		// engages on persistent short/long alternation at X3+ (<= +4% budget), and relaxes when steady.
		VulkanPolicy::PresentPacer alt{};
		uint64_t at = 4'000'000'000ull;
		for (int i = 0; i < 6; ++i) { alt.OnBatchStart(at, 2); at += 16 * ms; }
		CHECK(!alt.alternationActive);
		// Persistent 14 ms / 19 ms alternation (> 15% swing, < 30% hitch threshold)
		for (int i = 0; i < 8; ++i)
		{
			alt.OnBatchStart(at, 2);
			at += (i % 2 == 0 ? 14 : 19) * ms;
		}
		CHECK(alt.alternationActive);
		const uint64_t maxAllowedStep = ((alt.emaBatchNs * 104ull / 100ull) * 92ull) / (3ull * 100ull);
		CHECK(alt.targetStepNs <= maxAllowedStep);
		// Steady frames disengage alternation automatically
		for (int i = 0; i < 10; ++i) { alt.OnBatchStart(at, 2); at += 16 * ms; }
		CHECK(!alt.alternationActive);
		// X2 (count == 1) must never engage alternation smoothing
		VulkanPolicy::PresentPacer alt2{};
		uint64_t a2 = 5'000'000'000ull;
		for (int i = 0; i < 10; ++i) { alt2.OnBatchStart(a2, 1); a2 += (i % 2 == 0 ? 13 : 20) * ms; }
		CHECK(!alt2.alternationActive);
	}

	// ---- Vulkan MFG swapchain image count policy (6 -> 8 double-buffered 4x MFG)
	{
		using VulkanPolicy::ParseSwapchainBufferTarget;
		using VulkanPolicy::RecommendSwapchainImageCount;

		CHECK(ParseSwapchainBufferTarget(L"") == 8u);
		CHECK(ParseSwapchainBufferTarget(L"  ") == 8u);
		CHECK(ParseSwapchainBufferTarget(L"0") == 0u);
		CHECK(ParseSwapchainBufferTarget(L"off") == 0u);
		CHECK(ParseSwapchainBufferTarget(L"FALSE") == 0u);
		CHECK(ParseSwapchainBufferTarget(L"6") == 6u);
		CHECK(ParseSwapchainBufferTarget(L"8") == 8u);
		CHECK(ParseSwapchainBufferTarget(L"10") == 10u);
		CHECK(ParseSwapchainBufferTarget(L"12") == 12u);
		CHECK(ParseSwapchainBufferTarget(L"5") == 8u);
		CHECK(ParseSwapchainBufferTarget(L"16") == 8u);
		CHECK(ParseSwapchainBufferTarget(L"abc") == 8u);

		// Standard Streamline 6-buffer swapchain boosted to 8 when driver allows (capMax == 0 unbounded or >= 8)
		CHECK(RecommendSwapchainImageCount(6u, 2u, 0u, 8u) == 8u);
		CHECK(RecommendSwapchainImageCount(6u, 2u, 8u, 8u) == 8u);
		CHECK(RecommendSwapchainImageCount(6u, 2u, 16u, 8u) == 8u);
		// Clamped to driver maxImageCount
		CHECK(RecommendSwapchainImageCount(6u, 2u, 7u, 8u) == 7u);
		CHECK(RecommendSwapchainImageCount(6u, 2u, 6u, 8u) == 6u);
		// Non-MFG game swapchains (< 6 buffers) are never touched
		CHECK(RecommendSwapchainImageCount(3u, 2u, 8u, 8u) == 3u);
		CHECK(RecommendSwapchainImageCount(4u, 2u, 8u, 8u) == 4u);
		// Disabled or already >= target
		CHECK(RecommendSwapchainImageCount(6u, 2u, 8u, 0u) == 6u);
		CHECK(RecommendSwapchainImageCount(8u, 2u, 16u, 8u) == 8u);
		CHECK(RecommendSwapchainImageCount(10u, 2u, 16u, 8u) == 10u);
	}

	// Sustained FPS drop (120 FPS menu -> 60 FPS gameplay): 1st slow frame drains as hitch,
	// 2nd consecutive slow frame adapts EMA immediately instead of staying trapped in isHitch.
	{
		VulkanPolicy::PresentPacer p{};
		uint64_t t = 1'000'000'000ull;
		for (int i = 0; i < 6; ++i)
		{
			p.OnBatchStart(t, 3u);
			for (uint32_t k = 0; k < 4u; ++k)
				p.ComputePresentWaitNs(t + k * 2'000'000ull, false);
			t += 8'333'333ull; // 120 FPS
		}
		CHECK(p.emaBatchNs >= 8'000'000ull && p.emaBatchNs <= 8'700'000ull);
		// 1st slow frame (16.67 ms): single hitch -> drains without inflating EMA
		t += 8'333'333ull; // delta = 16.67 ms
		p.OnBatchStart(t, 3u);
		for (uint32_t k = 0; k < 4u; ++k)
			p.ComputePresentWaitNs(t + k * 2'000'000ull, false);
		CHECK(p.skipBatch);
		CHECK(p.emaBatchNs < 10'000'000ull);
		// 2nd consecutive slow frame (16.67 ms): real regime shift -> adopts 16.67 ms & resumes pacing
		t += 16'666'667ull;
		p.OnBatchStart(t, 3u);
		CHECK(!p.skipBatch);
		CHECK(p.emaBatchNs >= 16'000'000ull && p.emaBatchNs <= 17'000'000ull);
	}

	// CameraMotionScale + DX12/Vulkan reset-decision loop regression tests:
	// 1) Isolated teleport (1000) followed by 100 normal steps (1.0) must NOT poison threshold (stays <= 12.0).
	// 2) Consistent cm-scale movement (12.0/frame for 100 frames) must bootstrap in 5 frames instead of 100 resets.
	{
		auto simulateLoop = [](const float* steps, size_t count, uint32_t& outResets, float& outCutThresh) {
			XeFgEnabler::CameraMotionScale scale;
			uint32_t quiet = 0u;
			outResets = 0u;
			for (size_t i = 0; i < count; ++i)
			{
				bool reset = false;
				if (quiet > 0u)
					--quiet;
				const float dist = steps[i];
				const float distSq = dist * dist;
				const float cutSq = scale.CutThresholdSq();
				const float hardSq = scale.HardTeleportThresholdSq();
				if (distSq > hardSq || (quiet == 0u && distSq > cutSq))
				{
					reset = true;
					quiet = 4u;
					++outResets;
				}
				scale.ObserveCandidate(dist, reset);
			}
			outCutThresh = std::sqrt(scale.CutThresholdSq());
		};

		float seqJump[101]{};
		seqJump[0] = 1000.0f;
		for (size_t i = 1; i < 101; ++i) seqJump[i] = 1.0f;
		uint32_t resetsJump = 0;
		float cutJump = 0.0f;
		simulateLoop(seqJump, 101, resetsJump, cutJump);
		CHECK(resetsJump == 1u);
		CHECK(cutJump <= 12.01f);

		float seqCm[100]{};
		for (size_t i = 0; i < 100; ++i) seqCm[i] = 12.0f;
		uint32_t resetsCm = 0;
		float cutCm = 0.0f;
		simulateLoop(seqCm, 100, resetsCm, cutCm);
		CHECK(resetsCm == 5u);
		CHECK(cutCm >= 143.9f && cutCm <= 144.1f);
	}

	// Stale-present cancellation (NSS-OFG): start with an actively paced batch (skipBatch == false, wait > 0),
	// then exceed emaBatchNs and prove skipBatch flips false -> true and drains immediately with 0 wait
	{
		VulkanPolicy::PresentPacer p;
		const uint64_t step = 16'000'000ull; // 16 ms base (~62.5 FPS)
		p.OnBatchStart(step * 1, 3);
		p.OnBatchStart(step * 2, 3);
		p.OnBatchStart(step * 3, 3);
		CHECK(!p.skipBatch);
		(void)p.ComputePresentWaitNs(step * 3 + 500'000ull, false);
		const uint64_t normalWait = p.ComputePresentWaitNs(step * 3 + 1'000'000ull, false);
		CHECK(normalWait > 0);
		CHECK(!p.skipBatch);
		const uint64_t staleWait = p.ComputePresentWaitNs(step * 3 + 20'000'000ull, false);
		CHECK(staleWait == 0);
		CHECK(p.skipBatch);
		const uint64_t followWait = p.ComputePresentWaitNs(step * 3 + 20'500'000ull, false);
		CHECK(followWait == 0);
	}

	// Intel Arc Battlemage (0x8086) 4 KiB alignment guard for pooled compute buffers in [4 KiB, 64 KiB]
	{
		CHECK(VulkanPolicy::SafeBufferAlignment(0x8086u, 0xE20Bu, 4096ull, 64ull) == 4096ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x8086u, 0xE20Bu, 32768ull, 256ull) == 4096ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x8086u, 0xE20Bu, 65536ull, 64ull) == 4096ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x8086u, 0xE20Bu, 65536ull, 65536ull) == 65536ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x8086u, 0xE20Bu, 2048ull, 64ull) == 64ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x8086u, 0xE20Bu, 131072ull, 64ull) == 64ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x1002u, 0xE20Bu, 16384ull, 64ull) == 64ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x10DEu, 0xE20Bu, 16384ull, 64ull) == 64ull);
		CHECK(VulkanPolicy::SafeBufferAlignment(0x8086u, 0x56A0u, 8192ull, 64ull) == 64ull);
	}

	// Coarse optical-flow 4K+ recommendation policy
	{
		CHECK(VulkanPolicy::ShouldUseCoarseFlow(3840u, 2160u));
		CHECK(VulkanPolicy::ShouldUseCoarseFlow(5120u, 2160u));
		CHECK(!VulkanPolicy::ShouldUseCoarseFlow(2560u, 1440u));
		CHECK(!VulkanPolicy::ShouldUseCoarseFlow(1920u, 1080u));
	}

	// CameraTurnGuard: sustained same-direction yaw flick suppresses false GhostBuster reset; instant cut still resets
	{
		XeFgEnabler::CameraTurnGuard guard;
		const float f0[3] = { 0.0f, 0.0f, 1.0f };
		const float f1[3] = { 0.766044f, 0.0f, 0.642788f }; // +50 deg yaw (cos=0.643 < 0.707)
		const float f2[3] = { 0.984808f, 0.0f, -0.173648f }; // +50 deg more yaw in same direction
		const bool t1 = guard.ObserveAndCheckSustainedTurn(f1, f0, 0.642788f);
		CHECK(!t1); // first frame of turn isn't yet a sustained streak
		const bool t2 = guard.ObserveAndCheckSustainedTurn(f2, f1, 0.642788f);
		CHECK(t2);  // second consecutive same-axis frame IS a sustained mouse turn
		// With sustainedTurn=true, 50 deg flick (cos=0.643 >= 0.342) does NOT false-reset GhostBuster:
		CHECK(!XeFgEnabler::ShouldGhostBusterReset(true, true, true, 0.642788f, 1.0f, 1.0f, true, true, 0.0f, 4.0f, t2));
		// Instant >70 deg cut (cos=0.20 < 0.342) STILL resets even if sustainedTurn=true:
		CHECK(XeFgEnabler::ShouldGhostBusterReset(true, true, true, 0.20f, 1.0f, 1.0f, true, true, 0.0f, 4.0f, true));
		// FOV jump STILL resets even during a sustained turn:
		CHECK(XeFgEnabler::ShouldGhostBusterReset(true, true, true, 0.642788f, 1.4f, 1.0f, true, true, 0.0f, 4.0f, true));
		// Camera finiteness & FOV ULP boundary (UniversalScalers-Vulkan temporal lifecycle hardening)
		const float qnan = std::numeric_limits<float>::quiet_NaN();
		const float pinf = std::numeric_limits<float>::infinity();
		CHECK(XeFgEnabler::IsFiniteCameraPose(1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 1.0f));
		CHECK(!XeFgEnabler::IsFiniteCameraPose(qnan, 2.0f, 3.0f, 0.0f, 0.0f, 1.0f));
		CHECK(!XeFgEnabler::IsFiniteCameraPose(1.0f, 2.0f, 3.0f, 0.0f, pinf, 1.0f));
		CHECK(XeFgEnabler::ShouldGhostBusterReset(true, true, true, qnan, 1.0f, 1.0f, true, true, 0.0f, 4.0f, false));
		CHECK(XeFgEnabler::ShouldGhostBusterReset(true, true, true, 1.0f, 1.0f, 1.0f, true, true, pinf, 4.0f, false));
		// Nominal +0.25f FOV delta rounded 1 ULP upward must not false-trigger a reset
		const float fovBase = 1.0f;
		const float fovExactPlus1Ulp = std::nextafter(fovBase + 0.25f, 2.0f);
		CHECK(!XeFgEnabler::ShouldGhostBusterReset(true, true, true, 1.0f, fovExactPlus1Ulp, fovBase, true, true, 0.0f, 4.0f, false));
		CHECK(XeFgEnabler::ShouldGhostBusterReset(true, true, true, 1.0f, fovBase + 0.26f, fovBase, true, true, 0.0f, 4.0f, false));
		CHECK(!XeFgEnabler::ShouldGhostBusterReset(true, true, true, 1.0f, qnan, fovBase, true, true, 0.0f, 4.0f, false));
		// Sustained NaN camera coordinates (e.g. 20 frames of cutscene/menu): must reset strictly once, not every 5 frames
		{
			bool hasPrevCam = true;
			uint32_t quietFrames = 0u;
			uint32_t resetCount = 0u;
			for (int frame = 0; frame < 20; ++frame)
			{
				bool frameReset = false;
				if (quietFrames > 0u)
					--quietFrames;
				XeFgEnabler::HandleNonFiniteCameraPose(true, frameReset, hasPrevCam, quietFrames, 4u);
				if (frameReset)
					++resetCount;
			}
			CHECK(resetCount == 1u);
			CHECK(!hasPrevCam);
		}
	}

	// HwFlipQueue state helper
	{
		CHECK(std::string_view(HwFlipQueue::StateName(HwFlipQueue::State::Enabled)) == "enabled");
		CHECK(std::string_view(HwFlipQueue::StateName(HwFlipQueue::State::Disabled)) == "disabled");
		CHECK(std::string_view(HwFlipQueue::StateName(HwFlipQueue::State::Unknown)) == "unknown");
	}

	// DRED stage attribution (before / inside / after / no_xefg)
	{
		using namespace DredAttribution;
		const auto r0 = Classify(5, 10, nullptr, 0);
		CHECK(r0.location == Location::NoXefg && !r0.hasXefgSpan);

		const ContextEntry gameOnly[] = {
			{ 2, L"Game: ShadowPass", nullptr },
			{ 7, L"Game: PostProcess", nullptr },
		};
		const auto r1 = Classify(5, 10, gameOnly, 2);
		CHECK(r1.location == Location::NoXefg && !r1.hasXefgSpan);

		const ContextEntry entries[] = {
			{ 1,  L"Game: GBuffer", nullptr },
			{ 5,  L"dlssg-to-xefg: wmma-batch", nullptr },
			{ 9,  L"dlssg-to-xefg: execute", nullptr },
			{ 15, L"Game: PresentUI", nullptr },
		};

		const auto before = Classify(3, 20, entries, 4);
		CHECK(before.location == Location::BeforeXefg);
		CHECK(before.hasXefgSpan && before.xefgBegin == 5 && before.xefgEnd == 14);
		CHECK(before.activeStageW == nullptr);

		const auto inside1 = Classify(6, 20, entries, 4);
		CHECK(inside1.location == Location::InsideXefg);
		CHECK(inside1.activeStageW != nullptr && std::wstring_view(inside1.activeStageW) == L"dlssg-to-xefg: wmma-batch");
		CHECK(inside1.activeStageIndex == 5);

		const auto inside2 = Classify(14, 20, entries, 4);
		CHECK(inside2.location == Location::InsideXefg);
		CHECK(inside2.activeStageW != nullptr && std::wstring_view(inside2.activeStageW) == L"dlssg-to-xefg: execute");
		CHECK(inside2.activeStageIndex == 9);

		const auto after = Classify(15, 20, entries, 4);
		CHECK(after.location == Location::AfterXefg);
		CHECK(after.xefgBegin == 5 && after.xefgEnd == 14);

		const ContextEntry unsorted[] = {
			{ 12, nullptr, "dlssg-to-xefg: wmma-copy" },
			{ 4,  nullptr, "" },
			{ 8,  nullptr, "dlssg-to-xefg: execute-dot4" },
		};
		const auto rt = Classify(16, 20, unsorted, 3);
		CHECK(rt.location == Location::InsideXefg);
		CHECK(rt.xefgBegin == 8 && rt.xefgEnd == 19);
		CHECK(rt.activeStageA != nullptr && std::string_view(rt.activeStageA) == "dlssg-to-xefg: wmma-copy");
		CHECK(std::string_view(LocationName(Location::InsideXefg)) == "inside_xefg");
	}

	// Vulkan HUD storage image view format resolution (BGRA8 -> RGBA8 zero-copy mutable alias fallback)
	{
		using namespace VulkanPolicy;
		CHECK(ColorStorageViewFormat(Dxgi::R10G10B10A2Unorm, true) == Vk::A2B10G10R10UnormPack32);
		CHECK(ColorStorageViewFormat(Dxgi::R10G10B10A2Unorm, false) == Vk::A2B10G10R10UnormPack32);
		CHECK(ColorStorageViewFormat(Dxgi::R8G8B8A8Unorm, true) == Vk::R8G8B8A8Unorm);
		CHECK(ColorStorageViewFormat(Dxgi::R8G8B8A8Unorm, false) == Vk::R8G8B8A8Unorm);
		CHECK(ColorStorageViewFormat(Dxgi::B8G8R8A8Unorm, true) == Vk::B8G8R8A8Unorm);
		CHECK(ColorStorageViewFormat(Dxgi::B8G8R8A8Unorm, false) == Vk::R8G8B8A8Unorm);
		CHECK(ColorStorageViewFormat(Dxgi::Unknown, false) == Vk::R8G8B8A8Unorm);

		// One-time HDR10 bootstrap reinit (1 -> maxFrames) policy
		CHECK(NeedsHdrBootstrapReinit(Dxgi::R10G10B10A2Unorm, 5u, false));
		CHECK(NeedsHdrBootstrapReinit(Dxgi::R10G10B10A2Unorm, 2u, false));
		CHECK(!NeedsHdrBootstrapReinit(Dxgi::R10G10B10A2Unorm, 1u, false));
		CHECK(!NeedsHdrBootstrapReinit(Dxgi::R10G10B10A2Unorm, 5u, true));
		CHECK(!NeedsHdrBootstrapReinit(Dxgi::R8G8B8A8Unorm, 5u, false));
		CHECK(!NeedsHdrBootstrapReinit(Dxgi::B8G8R8A8Unorm, 5u, false));
		CHECK(!NeedsHdrBootstrapReinit(Dxgi::R16G16B16A16Float, 5u, false));

		// Opt-in VK_AMD_anti_lag device-create guard (feature bit, single-GPU, game-owned ext/struct)
		CHECK(CanEnableAmdAntiLag(true, 0x1002u, true, true, 1u, false, false));
		CHECK(CanEnableAmdAntiLag(true, 0x1002u, true, true, 0u, false, false));
		CHECK(!CanEnableAmdAntiLag(false, 0x1002u, true, true, 1u, false, false));
		CHECK(!CanEnableAmdAntiLag(true, 0x10DEu, true, true, 1u, false, false));
		CHECK(!CanEnableAmdAntiLag(true, 0x1002u, false, true, 1u, false, false));
		CHECK(!CanEnableAmdAntiLag(true, 0x1002u, true, false, 1u, false, false));
		CHECK(!CanEnableAmdAntiLag(true, 0x1002u, true, true, 2u, false, false));
		CHECK(!CanEnableAmdAntiLag(true, 0x1002u, true, true, 1u, true, false));
		CHECK(!CanEnableAmdAntiLag(true, 0x1002u, true, true, 1u, false, true));

		// Opt-in VK_AMD_anti_lag dispatch policy (OFF by default, AMD only, skips if game already enabled it)
		CHECK(ShouldDispatchAmdAntiLag(true, 0x1002u, true, false, false));
		CHECK(!ShouldDispatchAmdAntiLag(false, 0x1002u, true, false, false));
		CHECK(!ShouldDispatchAmdAntiLag(true, 0x10DEu, true, false, false));
		CHECK(!ShouldDispatchAmdAntiLag(true, 0x8086u, true, false, false));
		CHECK(!ShouldDispatchAmdAntiLag(true, 0x1002u, false, false, false));
		CHECK(!ShouldDispatchAmdAntiLag(true, 0x1002u, true, true, false));
		CHECK(!ShouldDispatchAmdAntiLag(true, 0x1002u, true, false, true));

		// Anti-Lag swapchain ownership + MFG real-frame gating
		CHECK(AmdAntiLagRests(3u, 1u));   // RADV with generated frames
		CHECK(AmdAntiLagRests(3u, 5u));
		CHECK(!AmdAntiLagRests(3u, 0u));  // it goes on where there are none
		CHECK(!AmdAntiLagRests(1u, 3u));  // AMD's own driver goes by the markers
		CHECK(!AmdAntiLagRests(0u, 3u));  // a driver that isn't known

		CHECK(!IsRealFramePresentForAntiLag(false, 0u, 1u)); // unregistered / foreign swapchain: never fire
		CHECK(!IsRealFramePresentForAntiLag(false, 2u, 3u)); // unregistered swapchain even on real frame: never fire
		CHECK(IsRealFramePresentForAntiLag(true, 0u, 1u));   // FG paused/off: every present is a real frame
		CHECK(!IsRealFramePresentForAntiLag(true, 1u, 1u));  // 2x MFG: 1st present is interpolated -> skip
		CHECK(IsRealFramePresentForAntiLag(true, 1u, 2u));   // 2x MFG: 2nd present is real -> fire
		CHECK(!IsRealFramePresentForAntiLag(true, 2u, 1u));  // 3x MFG: interp 1 -> skip
		CHECK(!IsRealFramePresentForAntiLag(true, 2u, 2u));  // 3x MFG: interp 2 -> skip
		CHECK(IsRealFramePresentForAntiLag(true, 2u, 3u));   // 3x MFG: real frame 3 -> fire once
		CHECK(!IsRealFramePresentForAntiLag(true, 2u, 4u));  // 3x MFG: extra present before next batch -> skip
		CHECK(!IsRealFramePresentForAntiLag(true, 3u, 1u));  // 4x MFG: interp 1 -> skip
		CHECK(!IsRealFramePresentForAntiLag(true, 3u, 3u));  // 4x MFG: interp 3 -> skip
		CHECK(IsRealFramePresentForAntiLag(true, 3u, 4u));   // 4x MFG: real frame 4 -> fire once
		CHECK(!IsRealFramePresentForAntiLag(true, 3u, 5u));  // 4x MFG: extra present before next batch -> skip
		// OptiScaler's menu is open: DLSS-G is off, the network isn't called and nothing says that it paused. 100 presents come after a
		// batch, and before this every one of them went by as a generated frame, so Anti-Lag 2 had no marker until the menu closed
		for (const uint32_t generated : { 1u, 2u, 3u, 5u })
		{
			uint32_t inBatch = 0u, after = 0u, first = 0u;
			for (uint32_t present = 1u; present <= generated + 1u + 100u; ++present)
				if (IsRealFramePresentForAntiLag(true, generated, present))
				{
					++(present <= generated + 1u ? inBatch : after);
					if (present > generated + 1u && first == 0u)
						first = present;
				}
			CHECK(inBatch == 1u);
			CHECK(first == 2u * (generated + 1u) + 1u); // a whole batch's worth of presents without a batch
			CHECK(after == 100u - (generated + 1u));    // and from there on every one
		}

		// D3D12->Vulkan WMMA context-init failure backoff & ResetContext preservation (FH6 menu toggle storm)
		CHECK(!CanRetryFailedWmmaContext(1u, 0ull, true));       // same settings, <10s cooldown -> skip
		CHECK(!CanRetryFailedWmmaContext(1u, 9999ull, true));    // still inside 10s cooldown -> skip
		CHECK(CanRetryFailedWmmaContext(1u, 10000ull, true));    // cooldown elapsed, attempt < 3 -> retry
		CHECK(CanRetryFailedWmmaContext(2u, 15000ull, true));    // cooldown elapsed, attempt < 3 -> retry
		CHECK(!CanRetryFailedWmmaContext(3u, 60000ull, true));   // 3 failures reached -> stop retrying same settings
		CHECK(CanRetryFailedWmmaContext(3u, 0ull, false));       // settings changed -> retry immediately
		CHECK(!ShouldResetWmmaFailedState(false));               // menu toggle without live context -> keep backoff
		CHECK(ShouldResetWmmaFailedState(true));                 // tearing down working context -> reset backoff

		// Standalone SPIR-V override validation (splat_motion_aware*.spv)
		CHECK(IsValidSpirvBlob(20u, 0x07230203u));
		CHECK(IsValidSpirvBlob(4096u, 0x07230203u));
		CHECK(!IsValidSpirvBlob(16u, 0x07230203u));              // truncated header
		CHECK(!IsValidSpirvBlob(22u, 0x07230203u));              // not 4-byte word aligned
		CHECK(!IsValidSpirvBlob(20u, 0x43425844u));              // DXBC magic, not SPIR-V
		CHECK(!IsValidSpirvBlob(2u * 1024u * 1024u, 0x07230203u)); // > 1 MiB rejected

		// Camera near/far normalization for BOTH depthInverted=true and depthInverted=false
		{
			float n = 0.15f, f = 10000.0f; bool inv = false;
			CHECK(!NormalizeCameraPlanes(n, f, inv) && Near(n, 0.15f) && Near(f, 10000.0f) && !inv);
			float nInf = 0.15f, fInf = 0.0f; bool invInf = true;
			CHECK(!NormalizeCameraPlanes(nInf, fInf, invInf) && Near(nInf, 0.15f) && Near(fInf, 0.0f) && invInf);
			float nSwapT = 10000.0f, fSwapT = 0.15f; bool invT = true;
			CHECK(NormalizeCameraPlanes(nSwapT, fSwapT, invT) && Near(nSwapT, 0.15f) && Near(fSwapT, 10000.0f) && invT);
			float nSwapF = 10000.0f, fSwapF = 0.15f; bool invF = false;
			CHECK(NormalizeCameraPlanes(nSwapF, fSwapF, invF) && Near(nSwapF, 0.15f) && Near(fSwapF, 10000.0f) && invF);
			float nMan = 10000.0f, fMan = 0.15f; bool invMan = false;
			CHECK(NormalizeCameraPlanes(nMan, fMan, invMan, /*allowPromoteInverted=*/false) && Near(nMan, 0.15f) && Near(fMan, 10000.0f) && !invMan);

			// DepthPolarityLatch: requires 8 consecutive mismatched frames before latching, holds latched value
			// across menu/loading frames with no valid matrix, resists 1-frame glitches, and yields to manual override.
			DepthPolarityLatch latch;
			bool latchedNow = false;
			for (int i = 0; i < 7; ++i)
				CHECK(!latch.Resolve(false, true, true, true, &latchedNow) && !latchedNow && !latch.IsLatched());
			CHECK(latch.Resolve(false, true, true, true, &latchedNow) && latchedNow && latch.IsLatched());
			// Menu/loading frame (hasInferred == false) holds latched true instead of flipping back to false.
			CHECK(latch.Resolve(false, true, false, false, &latchedNow) && !latchedNow);
			// Single opposite-polarity glitch does not unlatch.
			CHECK(latch.Resolve(false, true, true, false, &latchedNow) && !latchedNow);
			CHECK(latch.Resolve(false, true, true, true, &latchedNow) && !latchedNow);
			// Manual override immediately takes effect and clears the latch.
			CHECK(!latch.Resolve(false, false, true, true, &latchedNow) && !latch.IsLatched());
			float mRefInv[16], mSwappedT[16], mSwappedF[16];
			Projection(2.0f, 1.0f, 101.0f, 1.5707964f, true, mRefInv);
			Projection(2.0f, 101.0f, 1.0f, 1.5707964f, true, mSwappedT);
			Projection(2.0f, 101.0f, 1.0f, 1.5707964f, false, mSwappedF);
			CHECK(Near(mRefInv[10], mSwappedT[10], 1e-5f) && Near(mRefInv[14], mSwappedT[14], 1e-4f));
			CHECK(Near(mRefInv[10], mSwappedF[10], 1e-5f) && Near(mRefInv[14], mSwappedF[14], 1e-4f));
		}

		// Hardened rolling VRAM drift diagnostic (120-frame warmup, 3 consecutive rising windows, budget-% threshold)
		{
			constexpr uint32_t kBudget16G = 16384u; // stepMin = 128 MiB, totalMin = 512 MiB
			VramDriftTracker t;
			CHECK(!t.Sample(0u, kBudget16G, 8u).ready);
			// 15 polls * 8 = 120 warmup frames skipped (startup surge ignored)
			for (int i = 0; i < 15; ++i)
				CHECK(!t.Sample(6000u + uint32_t(i * 100), kBudget16G, 8u).ready);
			// First post-warmup poll captures baseline = 8000 MiB
			CHECK(!t.Sample(8000u, kBudget16G, 8u).ready);
			// Window 1: rises +200 MiB (8200) -> logs baseline Info (not Warn: only 1 rising window)
			VramDriftReport r1{};
			for (int i = 0; i < 30; ++i)
				r1 = t.Sample(8200u, kBudget16G, 8u);
			CHECK(r1.ready && !r1.warn && r1.baselineMiB == 8000u && r1.deltaMiB == 200 && r1.risingStreak == 1u);
			// Window 2: rises +200 MiB (8400) -> silent (only 2 rising windows)
			VramDriftReport r2{};
			for (int i = 0; i < 30; ++i)
				r2 = t.Sample(8400u, kBudget16G, 8u);
			CHECK(!r2.ready);
			// Window 3: rises +200 MiB (8600, total +600 >= 512) -> 3 consecutive rising windows -> WARN
			VramDriftReport r3{};
			for (int i = 0; i < 30; ++i)
				r3 = t.Sample(8600u, kBudget16G, 8u);
			CHECK(r3.ready && r3.warn && r3.deltaMiB == 600 && r3.risingStreak == 3u);
			t.Reset();
			CHECK(t.baselineMiB == 0u && t.warmupFrames == 0u && !t.baselineLogged);
		}

		// Shared Adaptive VRAM Guard state machine (D3D12 + Vulkan: gradual step-down, dwell, budget-% margins)
		{
			constexpr uint64_t kMiB = 1024ull * 1024ull;
			// 8 GB vs 24 GB margin scaling
			CHECK(VramGuardState::SafetyMarginBytes(8192ull * kMiB) > 200ull * kMiB);
			CHECK(VramGuardState::SafetyMarginBytes(24576ull * kMiB) > VramGuardState::SafetyMarginBytes(8192ull * kMiB));
			CHECK(VramGuardState::ReleaseMarginBytes(24576ull * kMiB) == 1546188226ull); // 6% of 24 GiB
			CHECK(VramGuardState::ReleaseMarginBytes(32768ull * kMiB) == 1536ull * kMiB); // upper clamp

			VramGuardState g;
			const uint64_t budget = 16384ull * kMiB;
			const uint64_t tightUsage = budget - VramGuardState::SafetyMarginBytes(budget) + 16ull * kMiB;
			const uint64_t comfortUsage = budget - VramGuardState::ReleaseMarginBytes(budget) - 64ull * kMiB;
			// Requested 3 generated frames (4x): tight steps down 3 -> 2 immediately
			CHECK(g.Update(tightUsage, budget, 3u, 1000ull) == VramGuardState::Transition::Engaged);
			CHECK(g.active && g.stepDown == 1u && g.EffectiveCount(3u) == 2u);
			// Crossing 2 -> 1 requires 2 consecutive tight polls (avoids 112 ms rebuild thrash)
			CHECK(g.Update(tightUsage, budget, 3u, 2000ull) == VramGuardState::Transition::None);
			CHECK(g.EffectiveCount(3u) == 2u);
			CHECK(g.Update(tightUsage, budget, 3u, 3000ull) == VramGuardState::Transition::Engaged);
			CHECK(g.EffectiveCount(3u) == 1u);
			// Stepping back up 1 -> 2 requires 10s dwell
			CHECK(g.Update(comfortUsage, budget, 3u, 4000ull) == VramGuardState::Transition::None);
			CHECK(g.Update(comfortUsage, budget, 3u, 13000ull) == VramGuardState::Transition::None);
			CHECK(g.Update(comfortUsage, budget, 3u, 14000ull) == VramGuardState::Transition::Easing);
			CHECK(g.EffectiveCount(3u) == 2u);
			// Stepping back up 2 -> 3 requires 3s dwell
			CHECK(g.Update(comfortUsage, budget, 3u, 15000ull) == VramGuardState::Transition::None);
			CHECK(g.Update(comfortUsage, budget, 3u, 18000ull) == VramGuardState::Transition::Released);
			CHECK(!g.active && g.stepDown == 0u && g.EffectiveCount(3u) == 3u);
			// Memory that Windows has moved off the card counts where there is little room, and not where there is plenty. It never takes the last step to 2x
			{
				VramGuardState m;
				const uint64_t between = budget - (VramGuardState::SafetyMarginBytes(budget) + VramGuardState::ReleaseMarginBytes(budget)) / 2u;
				CHECK(m.Update(comfortUsage, budget, 3u, 1000ull, true) == VramGuardState::Transition::None && !m.active);
				CHECK(m.Update(between, budget, 3u, 2000ull) == VramGuardState::Transition::None && !m.active);
				CHECK(m.Update(between, budget, 3u, 3000ull, true) == VramGuardState::Transition::Engaged && m.EffectiveCount(3u) == 2u);
				for (uint64_t t = 3100ull; t < 9000ull; t += 100ull)
					m.Update(between, budget, 3u, t, t % 2000ull == 0u);
				CHECK(m.EffectiveCount(3u) == 2u);
			}
			// A window that isn't in front: Windows promises less, and nothing is short
			{
				FrontBudget b;
				CHECK(b.Of(6309ull * kMiB, false, false) == 6309ull * kMiB); // never in front: what Windows says
				CHECK(b.Of(7249ull * kMiB, true, false) == 7249ull * kMiB);
				CHECK(b.Of(6309ull * kMiB, false, false) == 7249ull * kMiB);
				CHECK(b.Of(7300ull * kMiB, false, false) == 7300ull * kMiB);
				VramGuardState in, out;
				FrontBudget c;
				const uint64_t used = 6250ull * kMiB;
				CHECK(in.Update(used, c.Of(7249ull * kMiB, true, false), 3u, 1000ull) == VramGuardState::Transition::None);
				CHECK(in.Update(used, c.Of(6309ull * kMiB, false, false), 3u, 2000ull) == VramGuardState::Transition::None && !in.active);
				CHECK(out.Update(used, 6309ull * kMiB, 3u, 2000ull) == VramGuardState::Transition::Engaged);
				// Somebody does need it: something was moved off, or much less is promised. That lasts until the game is in front again
				CHECK(b.Of(6309ull * kMiB, false, true) == 6309ull * kMiB && b.Of(6309ull * kMiB, false, false) == 6309ull * kMiB);
				CHECK(b.Of(7249ull * kMiB, true, true) == 7249ull * kMiB && b.Of(6309ull * kMiB, false, false) == 7249ull * kMiB);
				CHECK(b.Of(5000ull * kMiB, false, false) == 5000ull * kMiB && b.Of(6309ull * kMiB, false, false) == 6309ull * kMiB);
			}
			// What Intel's swap chain says that it showed
			{
				using Counter = xefg_host_shown::Counter;
				Counter c;
				for (uint32_t i = 0u; i + 1u < Counter::kFirst; ++i)
					CHECK(c.Add(i == 0u ? 1u : 2u, 0, true) == Counter::Says::Nothing && c.Last().pictures == 0u);
				CHECK(c.Add(1u, 0, false) == Counter::Says::Nothing && c.Add(0u, 0, true) == Counter::Says::Nothing && c.Last().pictures == 0u); // off, or nothing was shown
				CHECK(c.Add(2u, 0, true) == Counter::Says::First);
				CHECK(c.Last().pictures == Counter::kFirst && c.Last().alone == 1u && c.Last().shown == 2u * Counter::kFirst - 1u);
				const auto window = [&](uint32_t alone) {
					Counter::Says says = Counter::Says::Nothing;
					for (uint32_t i = 0u; i < Counter::kWindow; ++i)
						says = c.Add(i < alone ? 1u : 4u, i < alone ? -9 : 0, true);
					return says;
				};
				CHECK(window(0u) == Counter::Says::Nothing && c.Last().Each() == 4.0 && c.Last().alone == 0u);
				CHECK(window(Counter::kWindow / 10u - 1u) == Counter::Says::Nothing); // now and then is nothing to say
				CHECK(window(Counter::kWindow / 3u) == Counter::Says::Gaps && c.Last().why == -9 && c.Last().Each() == 3.0);
				uint32_t lines = 2u;
				for (int i = 0; i < 40; ++i)
					lines += window(Counter::kWindow) == Counter::Says::Gaps;
				CHECK(lines == Counter::kMostLines);
				c.Reset();
				CHECK(c.Last().pictures == 0u);
			}
			// Adaptive WMMA wait timeout: clamp(1.5 * realFrameEma, 8 ms, 50 ms)
			CHECK(WmmaAdaptiveWaitTimeoutNs(0u) == 25'000'000ull);       // warmup default 25 ms
			CHECK(WmmaAdaptiveWaitTimeoutNs(4'000u) == 8'000'000ull);    // 250 fps -> 8 ms floor
			CHECK(WmmaAdaptiveWaitTimeoutNs(16'667u) == 25'000'500ull);  // 60 fps -> 25 ms
			CHECK(WmmaAdaptiveWaitTimeoutNs(25'000u) == 37'500'000ull);  // 40 fps -> 37.5 ms
			CHECK(WmmaAdaptiveWaitTimeoutNs(40'000u) == 50'000'000ull);  // 25 fps -> 50 ms cap
			CHECK(!ShouldReclaimClampedOutputs(false, 100u));
			CHECK(!ShouldReclaimClampedOutputs(true, 23u));
			CHECK(ShouldReclaimClampedOutputs(true, 24u));

			// Slow-leak detection (10-window cumulative baseline check + warn cooldown)
			VramDriftTracker slow;
			for (int i = 0; i < 15; ++i) slow.Sample(8000u, 16384u, 8u);
			slow.Sample(8000u, 16384u, 8u); // baseline = 8000 MiB
			VramDriftReport slowRep{};
			for (int w = 1; w <= 10; ++w)
			{
				for (int i = 0; i < 30; ++i)
					slowRep = slow.Sample(8000u + uint32_t(w * 60), 16384u, 8u); // +60 MiB/window (<128 fast threshold, +600 total >= 512)
				if (w < 10) CHECK(!slowRep.warn);
			}
			CHECK(slowRep.ready && slowRep.warn && slowRep.deltaMiB == 600 && slowRep.windowIndex == 10u);
			// Cooldown prevents immediate re-warning on the next 3 windows
			VramDriftReport cdRep{};
			for (int w = 1; w <= 3; ++w)
				for (int i = 0; i < 30; ++i)
					cdRep = slow.Sample(8600u + uint32_t(w * 200), 16384u, 8u);
			CHECK(!cdRep.warn);

			// One-time +700 MiB (or +2253 MiB iGPU scene) map load then flat for 100 windows: must NOT warn at all
			VramDriftTracker mapLoad;
			for (int i = 0; i < 15; ++i) mapLoad.Sample(8000u, 16384u, 8u);
			mapLoad.Sample(8000u, 16384u, 8u); // baseline = 8000 MiB
			int warnCount = 0;
			for (int w = 1; w <= 100; ++w)
			{
				VramDriftReport r{};
				for (int i = 0; i < 30; ++i)
					r = mapLoad.Sample(8700u, 16384u, 8u); // jumped +700 once (1 rising window < 3), then flat forever
				if (r.warn)
					++warnCount;
			}
			CHECK(warnCount == 0);

			// Two-step level/zone load (+1500 MiB at window 1, +750 MiB at window 4, then flat): only 2 rising windows < 3 -> no warning
			VramDriftTracker twoStepLoad;
			for (int i = 0; i < 15; ++i) twoStepLoad.Sample(2700u, 16725u, 8u);
			twoStepLoad.Sample(2700u, 16725u, 8u); // baseline = 2700 MiB
			int twoStepWarns = 0;
			for (int w = 1; w <= 20; ++w)
			{
				const uint32_t usage = (w < 4) ? 4200u : 4950u;
				VramDriftReport r{};
				for (int i = 0; i < 30; ++i)
					r = twoStepLoad.Sample(usage, 16725u, 8u);
				if (r.warn)
					++twoStepWarns;
			}
			CHECK(twoStepWarns == 0);

			// Non-consecutive scene-load steps (+200 MiB on windows 2, 5, 8 then flat on 9..10 -> 0 consecutive rising windows):
			// v17r62: must NOT emit a false "possible VRAM leak" warning with 0 consecutive rising windows.
			VramDriftTracker intermittentSlow;
			for (int i = 0; i < 15; ++i) intermittentSlow.Sample(8000u, 16384u, 8u);
			intermittentSlow.Sample(8000u, 16384u, 8u); // baseline = 8000 MiB
			VramDriftReport interRep{};
			uint32_t interUsage = 8000u;
			for (int w = 1; w <= 10; ++w)
			{
				if (w == 2 || w == 5 || w == 8)
					interUsage += 200u;
				for (int i = 0; i < 30; ++i)
					interRep = intermittentSlow.Sample(interUsage, 16384u, 8u);
				CHECK(!interRep.warn);
			}
			CHECK(!interRep.warn && interRep.risingStreak == 0u);
			intermittentSlow.Reset();
			CHECK(intermittentSlow.slowRisingWindows == 0u && intermittentSlow.slowRisingStreak == 0u);
		}
	}

	// Vulkan ICD direct-bypass policy helpers (v15r8)
	{
		CHECK(VulkanPolicy::IsKnownVulkanIcdName(L"amdvlk64.dll"));
		CHECK(VulkanPolicy::IsKnownVulkanIcdName(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\u0412\\AMDVLK64.DLL"));
		CHECK(VulkanPolicy::IsKnownVulkanIcdName(L"C:/Windows/System32/nvoglv64.dll"));
		CHECK(VulkanPolicy::IsKnownVulkanIcdName(L"igvk64.dll"));
		CHECK(VulkanPolicy::IsKnownVulkanIcdName(L"xe_vk64.dll"));
		CHECK(VulkanPolicy::IsKnownVulkanIcdName(L"igxelpicd64.dll"));
		CHECK(VulkanPolicy::IsKnownVulkanIcdName(L"winevulkan.dll"));
		CHECK(!VulkanPolicy::IsKnownVulkanIcdName(L""));
		CHECK(!VulkanPolicy::IsKnownVulkanIcdName(L"vulkan-1.dll"));
		CHECK(!VulkanPolicy::IsKnownVulkanIcdName(L"C:\\Games\\OptiScaler.dll"));
		CHECK(!VulkanPolicy::IsKnownVulkanIcdName(L"RTSSHooks64.dll"));

		CHECK(!VulkanPolicy::ShouldBypassWmmaDeviceProc(""));
		CHECK(!VulkanPolicy::ShouldBypassWmmaDeviceProc("vkDestroyDevice"));
		CHECK(VulkanPolicy::ShouldBypassWmmaDeviceProc("vkQueueSubmit2"));
		CHECK(VulkanPolicy::ShouldBypassWmmaDeviceProc("vkCreateCommandPool"));
		CHECK(VulkanPolicy::ShouldBypassWmmaDeviceProc("vkCmdDispatch"));

		// Pure DirectIcdResolver::Init decision tests (v15r9): no layer, wrapping layer, unknown ICD, gdpa wrong module
		int dummyIcdMod = 0, dummyOtherMod = 0, dummyLoaderFn = 0, dummyLayerFn = 0, dummyGdpaFn = 0;
		VulkanPolicy::DirectIcdInitProbe validProbe{};
		validProbe.allowBypass = true;
		validProbe.loaderProbeFn = &dummyLoaderFn;
		validProbe.probeModule = &dummyIcdMod;
		validProbe.probeModulePath = L"C:\\Windows\\System32\\amdvlk64.dll";
		validProbe.icdGdpaFn = &dummyGdpaFn;
		validProbe.icdGdpaModule = &dummyIcdMod;
		validProbe.icdProbeFn = &dummyLoaderFn;
		CHECK(VulkanPolicy::ShouldEnableDirectIcdBypass(validProbe));

		// Wrapping layer present: loader vkGetImageMemoryRequirements != ICD vkGetImageMemoryRequirements
		auto layerProbe = validProbe;
		layerProbe.icdProbeFn = &dummyLayerFn;
		CHECK(!VulkanPolicy::ShouldEnableDirectIcdBypass(layerProbe));

		// Unknown ICD DLL name
		auto unknownIcdProbe = validProbe;
		unknownIcdProbe.probeModulePath = L"C:\\Program Files\\SomeLayer\\vk_layer_custom.dll";
		CHECK(!VulkanPolicy::ShouldEnableDirectIcdBypass(unknownIcdProbe));

		// icdGdpa points outside probeModule (wrong module / hooked gdpa)
		auto wrongModProbe = validProbe;
		wrongModProbe.icdGdpaModule = &dummyOtherMod;
		CHECK(!VulkanPolicy::ShouldEnableDirectIcdBypass(wrongModProbe));

		// Killswitch disabled and null-pointer guards
		auto disabledProbe = validProbe;
		disabledProbe.allowBypass = false;
		CHECK(!VulkanPolicy::ShouldEnableDirectIcdBypass(disabledProbe));

		auto nullLoaderProbe = validProbe;
		nullLoaderProbe.loaderProbeFn = nullptr;
		CHECK(!VulkanPolicy::ShouldEnableDirectIcdBypass(nullLoaderProbe));

		auto nullGdpaProbe = validProbe;
		nullGdpaProbe.icdGdpaFn = nullptr;
		CHECK(!VulkanPolicy::ShouldEnableDirectIcdBypass(nullGdpaProbe));

		auto nullIcdProbe = validProbe;
		nullIcdProbe.icdProbeFn = nullptr;
		CHECK(!VulkanPolicy::ShouldEnableDirectIcdBypass(nullIcdProbe));

		// Pure DirectIcdResolver::Resolve decision tests
		int dummyDirectFn = 0;
		CHECK(VulkanPolicy::ShouldUseDirectIcdProc("vkQueueSubmit2", &dummyLayerFn, &dummyOtherMod, &dummyDirectFn, &dummyIcdMod, &dummyIcdMod));
		CHECK(!VulkanPolicy::ShouldUseDirectIcdProc("vkQueueSubmit2", &dummyLoaderFn, &dummyIcdMod, &dummyDirectFn, &dummyIcdMod, &dummyIcdMod)); // already direct
		CHECK(!VulkanPolicy::ShouldUseDirectIcdProc("vkDestroyDevice", &dummyLayerFn, &dummyOtherMod, &dummyDirectFn, &dummyIcdMod, &dummyIcdMod)); // always loader
		CHECK(!VulkanPolicy::ShouldUseDirectIcdProc("vkQueueSubmit2", &dummyLayerFn, &dummyOtherMod, &dummyDirectFn, &dummyOtherMod, &dummyIcdMod)); // direct outside ICD
		CHECK(!VulkanPolicy::ShouldUseDirectIcdProc("vkQueueSubmit2", &dummyLayerFn, &dummyOtherMod, nullptr, &dummyIcdMod, &dummyIcdMod)); // null direct
		CHECK(VulkanPolicy::ShouldUseDirectIcdProc("vkCreateCommandPool", nullptr, nullptr, &dummyDirectFn, &dummyIcdMod, &dummyIcdMod)); // loader null, direct valid
	}

	// In-game WMMA GPU timestamp benchmark helpers (v15r10)
	{
		// Normal delta: 200,000 ticks * 10 ns/tick = 2.0 ms
		const float ms1 = VulkanPolicy::ComputeGpuTimestampMs(1000000ull, 1200000ull, 64u, 10.0f);
		CHECK(ms1 > 1.999f && ms1 < 2.001f);

		// 36-bit wrap-around: (end - start) & ((1<<36)-1) = 100,000 ticks * 10 ns = 1.0 ms
		const uint64_t start36 = (1ull << 36) - 40000ull;
		const uint64_t end36 = 60000ull;
		const float msWrap36 = VulkanPolicy::ComputeGpuTimestampMs(start36, end36, 36u, 10.0f);
		CHECK(msWrap36 > 0.999f && msWrap36 < 1.001f);

		// 64-bit wrap-around: 50,000 ticks * 40 ns = 2.0 ms
		const float msWrap64 = VulkanPolicy::ComputeGpuTimestampMs(~0ull - 9999ull, 40000ull, 64u, 40.0f);
		CHECK(msWrap64 > 1.999f && msWrap64 < 2.001f);

		// Invalid inputs / outlier > 1000 ms rejected
		CHECK(VulkanPolicy::ComputeGpuTimestampMs(0ull, 100ull, 0u, 10.0f) < 0.0f);
		CHECK(VulkanPolicy::ComputeGpuTimestampMs(0ull, 100ull, 65u, 10.0f) < 0.0f);
		CHECK(VulkanPolicy::ComputeGpuTimestampMs(0ull, 100ull, 64u, 0.0f) < 0.0f);
		CHECK(VulkanPolicy::ComputeGpuTimestampMs(0ull, 200000000ull, 64u, 10.0f) < 0.0f); // 2000 ms > 1000 ms

		// GpuBenchWindow: first report at 60 batches, second report at 300 batches
		VulkanPolicy::GpuBenchWindow win;
		VulkanPolicy::GpuBenchReport rep{};
		for (uint32_t i = 1; i <= 59; ++i)
		{
			rep = win.Sample(1.5f, 3u);
			CHECK(!rep.ready);
		}
		rep = win.Sample(1.5f, 3u);
		CHECK(rep.ready);
		CHECK(rep.batches == 60u);
		CHECK(rep.genFrames == 3u);
		CHECK(rep.batchAvgMs > 1.499f && rep.batchAvgMs < 1.501f);
		CHECK(rep.perGenFrameAvgMs > 0.499f && rep.perGenFrameAvgMs < 0.501f);

		// Invalid samples ignored
		CHECK(!win.Sample(-1.0f, 3u).ready);
		CHECK(!win.Sample(1.5f, 0u).ready);

		// Second window requires 300 samples and computes percentiles accurately
		for (uint32_t i = 1; i <= 299; ++i)
		{
			rep = win.Sample(static_cast<float>(i) * 0.01f, 2u);
			CHECK(!rep.ready);
		}
		rep = win.Sample(3.00f, 2u);
		CHECK(rep.ready);
		CHECK(rep.batches == 300u);
		CHECK(rep.batchMinMs > 0.009f && rep.batchMinMs < 0.011f);
		CHECK(rep.batchMaxMs > 2.999f && rep.batchMaxMs < 3.001f);
		CHECK(rep.batchP50Ms > 1.49f && rep.batchP50Ms < 1.51f);
		CHECK(rep.batchP95Ms > 2.84f && rep.batchP95Ms < 2.86f);

		// Live WMMA LDS stride mode selector (v15r12)
		VulkanPolicy::SetWmmaLdsStrideMode(0);
		CHECK(VulkanPolicy::GetWmmaLdsStrideMode() == 0);
		CHECK(VulkanPolicy::WmmaLdsStrideValue(0) == 4);
		VulkanPolicy::SetWmmaLdsStrideMode(1);
		CHECK(VulkanPolicy::GetWmmaLdsStrideMode() == 1);
		CHECK(VulkanPolicy::WmmaLdsStrideValue(1) == 5);
		VulkanPolicy::SetWmmaLdsStrideMode(99); // clamps to default 0
		CHECK(VulkanPolicy::GetWmmaLdsStrideMode() == 0);
		CHECK(VulkanPolicy::WmmaLdsStrideValue(99) == 4);

		// Actual executed per-batch stride classification (v15r14)
		CHECK(VulkanPolicy::ClassifyBatchStride(0u, 0u) == VulkanPolicy::BatchStrideKind::None);
		CHECK(VulkanPolicy::ClassifyBatchStride(17u, 0u) == VulkanPolicy::BatchStrideKind::Stride4);
		CHECK(VulkanPolicy::ClassifyBatchStride(0u, 17u) == VulkanPolicy::BatchStrideKind::Stride5);
		CHECK(VulkanPolicy::ClassifyBatchStride(10u, 7u) == VulkanPolicy::BatchStrideKind::Mixed);
		CHECK(std::string(VulkanPolicy::BatchStrideTag(VulkanPolicy::BatchStrideKind::None)) == "none");
		CHECK(std::string(VulkanPolicy::BatchStrideTag(VulkanPolicy::BatchStrideKind::Stride4)) == "4");
		CHECK(std::string(VulkanPolicy::BatchStrideTag(VulkanPolicy::BatchStrideKind::Stride5)) == "5");
		CHECK(std::string(VulkanPolicy::BatchStrideTag(VulkanPolicy::BatchStrideKind::Mixed)) == "mixed");
		CHECK(VulkanPolicy::ClassifyBatchStride(16u, 0u, 1u) == VulkanPolicy::BatchStrideKind::Fallback);
		CHECK(VulkanPolicy::ClassifyBatchStride(0u, 16u, 1u) == VulkanPolicy::BatchStrideKind::Fallback);
		CHECK(VulkanPolicy::ClassifyBatchStride(8u, 8u, 1u) == VulkanPolicy::BatchStrideKind::Fallback);
		CHECK(std::string(VulkanPolicy::BatchStrideTag(VulkanPolicy::BatchStrideKind::Fallback)) == "fallback");

		// Unified AMD architecture classifier shared by D3D12 (wmma_route.cpp) and Vulkan (xvk_coopmat.cpp) (v15r16)
		using VulkanPolicy::AmdArch;
		using VulkanPolicy::ClassifyAmdArch;
		// RDNA 4 discrete
		CHECK(ClassifyAmdArch(0x1002u, 0x7550u, "AMD Radeon RX 9070 XT") == AmdArch::Rdna4);
		CHECK(ClassifyAmdArch(0x1002u, 0x7590u, "AMD Radeon RX 9060 XT") == AmdArch::Rdna4);
		CHECK(ClassifyAmdArch(0x1002u, 0x0000u, "AMD Radeon AI PRO R9700") == AmdArch::Rdna4);
		// RDNA 3 / 3.5 discrete & APUs (ROG Ally / Legion Go 780M, Strix Point 890M, Strix Halo 8060S, Krackan 860M)
		CHECK(ClassifyAmdArch(0x1002u, 0x744Cu, "AMD Radeon RX 7900 XTX") == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x15BFu, "AMD Radeon 780M Graphics") == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x15C8u, "AMD Radeon 760M Graphics") == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x150Eu, "AMD Radeon 890M Graphics") == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x1586u, "AMD Radeon 8060S Graphics") == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x1114u, "AMD Radeon 860M Graphics") == AmdArch::Rdna3);
		for (const uint32_t device : { 0x1900u, 0x1901u, 0x1902u }) // Hawk Point 1 and 2, Krackan 2, by the number alone
		{
			CHECK(ClassifyAmdArch(0x1002u, device, "") == AmdArch::Rdna3);
			CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, device, ""));
		}
		CHECK(ClassifyAmdArch(0x1002u, 0x0000u, "AMD Radeon 820M Graphics") == AmdArch::Rdna3);
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x0000u, "AMD Radeon Graphics (RADV GFX1153)"));
		// RADV uppercase device strings (case-insensitive matching)
		CHECK(ClassifyAmdArch(0x1002u, 0x0000u, "AMD Radeon Graphics (RADV GFX1103_R1)") == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x0000u, "AMD Radeon PRO W7900") == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x0000u, "AMD Custom GPU 0932 (RADV VANGOGH)") == AmdArch::Rdna2);
		// Legacy GCN 1 HD 7900 / HD 7700 must NOT misclassify as RDNA 3
		CHECK(ClassifyAmdArch(0x1002u, 0x6798u, "AMD Radeon HD 7900 Series") == AmdArch::Unknown);
		CHECK(ClassifyAmdArch(0x1002u, 0x683Du, "AMD Radeon HD 7700 Series") == AmdArch::Unknown);
		// Capability fallback: unrecognized AMD device with int8 16x16x16 Wave32 coopmat is at least RDNA 3
		CHECK(ClassifyAmdArch(0x1002u, 0x1999u, "Future AMD APU", true) == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x1999u, "Future AMD APU", false) == AmdArch::Unknown);
		// RDNA 2 discrete (incl. Navi 24 RX 6500 XT / 6400 0x743F) & APUs (Steam Deck LCD 0x163F & OLED Sephiroth 0x1435)
		CHECK(ClassifyAmdArch(0x1002u, 0x73BFu, "AMD Radeon RX 6800 XT") == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x743Fu, "AMD Radeon RX 6500 XT") == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x7422u, "AMD Radeon RX 6500M") == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x163Fu, "AMD Custom GPU 0405") == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x1435u, "AMD Custom GPU 0405") == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x1681u, "AMD Radeon 680M Graphics") == AmdArch::Rdna2);
		// Wide-string overload parity for D3D12 DXGI adapter descriptions
		CHECK(ClassifyAmdArch(0x1002u, 0x15BFu, std::wstring_view(L"AMD Radeon 780M Graphics")) == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x743Fu, std::wstring_view(L"AMD Radeon RX 6500 XT")) == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x1435u, std::wstring_view(L"AMD Custom GPU 0405")) == AmdArch::Rdna2);
		// Non-AMD vendors always return Unknown even if coopmat flag is set
		CHECK(ClassifyAmdArch(0x10DEu, 0x2684u, "NVIDIA GeForce RTX 4090", true) == AmdArch::Unknown);
		CHECK(ClassifyAmdArch(0x8086u, 0xE20Bu, "Intel Arc B580", true) == AmdArch::Unknown);

		// v17r100: Device-ID-only classification (empty name) matching upstream Rdna2() + Navi 33 0x73F0 exclusion
		CHECK(ClassifyAmdArch(0x1002u, 0x1506u, "") == AmdArch::Rdna2); // Mendocino (Radeon 610M)
		CHECK(ClassifyAmdArch(0x1002u, 0x13C0u, "") == AmdArch::Rdna2); // Granite Ridge iGPU
		CHECK(ClassifyAmdArch(0x1002u, 0x73FFu, "") == AmdArch::Rdna2); // Navi 23
		CHECK(ClassifyAmdArch(0x1002u, 0x73A0u, "") == AmdArch::Rdna2); // Navi 21
		CHECK(ClassifyAmdArch(0x1002u, 0x73DFu, "") == AmdArch::Rdna2); // RX 6700 XT
		CHECK(ClassifyAmdArch(0x1002u, 0x73F0u, "") == AmdArch::Rdna3); // Navi 33 (excluded from RDNA 2 range)
		CHECK(ClassifyAmdArch(0x1002u, 0x15BFu, "") == AmdArch::Rdna3); // Phoenix
		CHECK(ClassifyAmdArch(0x1002u, 0x1506u, std::wstring_view(L"")) == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x13C0u, std::wstring_view(L"")) == AmdArch::Rdna2);
		CHECK(ClassifyAmdArch(0x1002u, 0x73F0u, std::wstring_view(L"")) == AmdArch::Rdna3);
		CHECK(ClassifyAmdArch(0x1002u, 0x6798u, "Radeon HD 7900") == AmdArch::Unknown); // legacy GCN guard
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x1002u, 0x1506u, ""));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x1002u, 0x73F0u, ""));
	}

	{
		using VulkanPolicy::ClassifyDotProductTier;
		using VulkanPolicy::DotProductCaps;
		using VulkanPolicy::DotProductTier;
		using VulkanPolicy::DotProductTierName;
		CHECK(ClassifyDotProductTier({ false, true, true }) == DotProductTier::Unsupported);
		CHECK(ClassifyDotProductTier({ true, false, false }) == DotProductTier::Emulated);
		// RDNA 2 / Navi2 pattern: DotProductInput4x8BitPacked accelerated without native s8
		CHECK(ClassifyDotProductTier({ true, false, true }) == DotProductTier::Packed4x8);
		CHECK(ClassifyDotProductTier({ true, true, false }) == DotProductTier::Signed8Only);
		CHECK(std::strcmp(DotProductTierName(DotProductTier::Signed8Only), "signed8") == 0);
		CHECK(ClassifyDotProductTier({ true, true, true }) == DotProductTier::Native8BitAndPacked);
		CHECK(std::strcmp(DotProductTierName(DotProductTier::Unsupported), "unsupported") == 0);
		CHECK(std::strcmp(DotProductTierName(DotProductTier::Emulated), "emulated") == 0);
		CHECK(std::strcmp(DotProductTierName(DotProductTier::Packed4x8), "packed4x8") == 0);
		CHECK(std::strcmp(DotProductTierName(DotProductTier::Native8BitAndPacked), "native8+packed4x8") == 0);
	}

	// ---- per-layer cooperative-matrix timing window (XEFG_COOP_MATRIX_LAYER_BENCH)
	{
		using VulkanPolicy::CoopLayerBenchWindow;
		CoopLayerBenchWindow w;
		// Layer 3 runs twice per batch at 0.5 ms, layer 10 once at 0.25 ms, layer 15 once at 1.0 ms
		for (uint32_t b = 0; b + 1u < CoopLayerBenchWindow::kReportBatches; ++b)
		{
			w.AddLaunch(3, 0.5f);
			w.AddLaunch(3, 0.5f);
			w.AddLaunch(10, 0.25f);
			w.AddLaunch(15, 1.0f);
			CHECK(!w.EndBatch(3, b == 0 ? 2u : 0u).ready);
		}
		w.AddLaunch(3, 0.5f);
		w.AddLaunch(3, 0.5f);
		w.AddLaunch(10, 0.25f);
		w.AddLaunch(15, 1.0f);
		// Ignored: layer 0, layer past the table, negative or absurd times
		w.AddLaunch(0, 1.0f);
		w.AddLaunch(18, 1.0f);
		w.AddLaunch(5, -1.0f);
		w.AddLaunch(5, 5000.0f);
		w.AddLaunch(5, std::numeric_limits<float>::quiet_NaN());
		const auto rep = w.EndBatch(3, 0u);
		CHECK(rep.ready);
		CHECK(rep.batches == CoopLayerBenchWindow::kReportBatches);
		CHECK(rep.genFrames == 3u);
		CHECK(rep.entryCount == 3u);
		CHECK(std::fabs(rep.timedMsPerBatch - 2.25f) < 1e-4f);
		CHECK(std::fabs(rep.droppedPerBatch - 2.0f / CoopLayerBenchWindow::kReportBatches) < 1e-6f);
		// Sorted by ms per batch, largest first: layer 3 (1.0 ms, 2 launches) ties layer 15 (1.0 ms, 1 launch); stable
		// order keeps the lower id first
		CHECK(rep.entries[0].layer == 3u && std::fabs(rep.entries[0].msPerBatch - 1.0f) < 1e-4f);
		CHECK(std::fabs(rep.entries[0].launchesPerBatch - 2.0f) < 1e-4f);
		CHECK(rep.entries[1].layer == 15u && std::fabs(rep.entries[1].launchesPerBatch - 1.0f) < 1e-4f);
		CHECK(rep.entries[2].layer == 10u && std::fabs(rep.entries[2].msPerBatch - 0.25f) < 1e-4f);
		CHECK(std::fabs(rep.entries[0].sharePercent - 100.0f / 2.25f) < 1e-2f);
		CHECK(std::fabs(rep.entries[0].sharePercent + rep.entries[1].sharePercent + rep.entries[2].sharePercent - 100.0f) < 1e-2f);
		// The window starts over
		CHECK(w.batches == 0u && w.launches[2] == 0u && w.dropped == 0u);
		w.AddLaunch(7, 0.1f);
		CHECK(!w.EndBatch(2, 0u).ready);
		w.Reset();
		CHECK(w.batches == 0u && w.launches[6] == 0u);
		// A window with nothing timed still reports, empty
		CoopLayerBenchWindow empty;
		CoopLayerBenchWindow::Report last{};
		for (uint32_t b = 0; b < CoopLayerBenchWindow::kReportBatches; ++b)
			last = empty.EndBatch(0u, 1u);
		CHECK(last.ready && last.entryCount == 0u && last.timedMsPerBatch == 0.0f && std::fabs(last.droppedPerBatch - 1.0f) < 1e-6f);
	}

	// ---- RDNA 4 default graphics queue, tri-state XEFG_D3D12_VULKAN_WMMA_GFX_QUEUE, and safe fallback
	{
		using VulkanPolicy::AmdArch;
		using VulkanPolicy::ParseWmmaQueuePreference;
		using VulkanPolicy::SelectWmmaQueueFamily;
		using VulkanPolicy::ShouldPreferWmmaGraphicsQueue;
		using VulkanPolicy::WmmaQueuePreference;

		CHECK(ParseWmmaQueuePreference(L"") == WmmaQueuePreference::Auto);
		CHECK(ParseWmmaQueuePreference(L"  auto  ") == WmmaQueuePreference::Auto);
		CHECK(ParseWmmaQueuePreference(L"1") == WmmaQueuePreference::ForceGraphics);
		CHECK(ParseWmmaQueuePreference(L" true ") == WmmaQueuePreference::ForceGraphics);
		CHECK(ParseWmmaQueuePreference(L"ON") == WmmaQueuePreference::ForceGraphics);
		CHECK(ParseWmmaQueuePreference(L"0") == WmmaQueuePreference::ForceCompute);
		CHECK(ParseWmmaQueuePreference(L" off ") == WmmaQueuePreference::ForceCompute);
		CHECK(ParseWmmaQueuePreference(L"FALSE") == WmmaQueuePreference::ForceCompute);

		// Auto defaults to graphics queue only on RDNA 4 (gfx12); RDNA 3 / RDNA 2 / non-AMD stay on async compute
		CHECK(ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::Auto, AmdArch::Rdna4));
		CHECK(!ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::Auto, AmdArch::Rdna3));
		CHECK(!ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::Auto, AmdArch::Rdna2));
		CHECK(!ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::Auto, AmdArch::Unknown));

		// Bidirectional env override
		CHECK(!ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::ForceCompute, AmdArch::Rdna4));
		CHECK(ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::ForceGraphics, AmdArch::Rdna3));
		CHECK(ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::ForceGraphics, AmdArch::Unknown));

		constexpr uint32_t kGfx = 0x1u;
		constexpr uint32_t kCmp = 0x2u;
		constexpr uint32_t kXfer = 0x4u;

		// Typical AMD queue layout: family 0 = GFX|CMP|XFER, family 1 = CMP|XFER, family 2 = XFER
		const uint32_t amdFams[] = { kGfx | kCmp | kXfer, kCmp | kXfer, kXfer };
		{
			const auto c = SelectWmmaQueueFamily(amdFams, 3u, /*preferGraphics=*/true);
			CHECK(c.family == 0u && c.hasGraphics && !c.fellBackFromPreferred);
		}
		{
			const auto c = SelectWmmaQueueFamily(amdFams, 3u, /*preferGraphics=*/false);
			CHECK(c.family == 1u && !c.hasGraphics && !c.fellBackFromPreferred);
		}

		// Fallback when family 0 has GRAPHICS only (no COMPUTE): falls back to family 1 with fellBackFromPreferred=true
		const uint32_t gfxNoCompute[] = { kGfx | kXfer, kCmp | kXfer };
		{
			const auto c = SelectWmmaQueueFamily(gfxNoCompute, 2u, /*preferGraphics=*/true);
			CHECK(c.family == 1u && !c.hasGraphics && c.fellBackFromPreferred);
		}

		// Fallback when no dedicated async compute family exists: async preference falls back to family 0
		const uint32_t gfxOnly[] = { kGfx | kCmp | kXfer, kXfer };
		{
			const auto c = SelectWmmaQueueFamily(gfxOnly, 2u, /*preferGraphics=*/false);
			CHECK(c.family == 0u && c.hasGraphics && c.fellBackFromPreferred);
		}

		// Cooperative matrix compute stage unsupported or no eligible family -> UINT32_MAX
		{
			const auto c = SelectWmmaQueueFamily(amdFams, 3u, /*preferGraphics=*/true, /*coopMatComputeSupported=*/false);
			CHECK(c.family == UINT32_MAX);
		}
		const uint32_t xferOnly[] = { kXfer };
		{
			const auto c = SelectWmmaQueueFamily(xferOnly, 1u, /*preferGraphics=*/true);
			CHECK(c.family == UINT32_MAX);
		}
	}

	// ---- CadenceDiagnostics periodic log window
	{
		CadenceDiagnostics::Tracker tr;
		CadenceDiagnostics::LogReport rep{};
		uint64_t t = 1'000'000'000ull; // 1s
		CHECK(!tr.Observe(t, 0, &rep) && !rep.ready);
		// 60 frames at 12.0 ms total with 2.0 ms downstream wait -> 10.0 ms base (100.0 FPS)
		for (uint32_t i = 0; i < CadenceDiagnostics::Tracker::kFirstLogWindowFrames; ++i)
		{
			t += 12'000'000ull;
			tr.Observe(t, 2'000'000ull, &rep);
			if (i + 1u < CadenceDiagnostics::Tracker::kFirstLogWindowFrames)
				CHECK(!rep.ready);
		}
		CHECK(rep.ready);
		CHECK(rep.frames == CadenceDiagnostics::Tracker::kFirstLogWindowFrames);
		CHECK(std::fabs(rep.baseMs - 10.0f) < 1e-3f);
		CHECK(std::fabs(rep.fps - 100.0f) < 1e-1f);
		CHECK(std::fabs(rep.waitAvgMs - 2.0f) < 1e-3f);
		CHECK(rep.reanchors == 0u);

		// Interruption (>= 500 ms) re-anchors without polluting the next 300-frame window
		t += 600'000'000ull;
		CHECK(tr.Observe(t, 0, &rep) && !rep.ready);
		for (uint32_t i = 0; i < CadenceDiagnostics::Tracker::kLogWindowFrames; ++i)
		{
			t += 16'000'000ull; // 16 ms base (62.5 FPS)
			tr.Observe(t, 0, &rep);
			if (i + 1u < CadenceDiagnostics::Tracker::kLogWindowFrames)
				CHECK(!rep.ready);
		}
		CHECK(rep.ready);
		CHECK(rep.frames == CadenceDiagnostics::Tracker::kLogWindowFrames);
		CHECK(std::fabs(rep.baseMs - 16.0f) < 1e-3f);
		CHECK(std::fabs(rep.fps - 62.5f) < 1e-1f);
		CHECK(rep.reanchors == 1u);
	}

	// ---- Lazy D3D12 MfgPort install guard (do not patch libxess_fg.dll on Intel native XMX or Fallback DP4a)
	{
		using VulkanPolicy::NeedsD3D12PortInstall;
		// 0=XmxPort, 1=Cuda, 2=Fallback, 3=XmxNative, 4=Wmma
		CHECK(!NeedsD3D12PortInstall(3, /*xmxReady=*/true));   // Intel Arc XMX (native): keep stock libxess_fg.dll untouched
		CHECK(NeedsD3D12PortInstall(3, /*xmxReady=*/false));   // Non-Intel with saved XMX (native): needs port for fallback
		CHECK(!NeedsD3D12PortInstall(2, /*xmxReady=*/true));   // Fallback (DP4a) on Intel: no port patch needed
		CHECK(!NeedsD3D12PortInstall(2, /*xmxReady=*/false));  // Fallback (DP4a) on AMD/NVIDIA: no port patch needed
		CHECK(NeedsD3D12PortInstall(0, /*xmxReady=*/true));    // Explicit XMX Port on Intel: install port
		CHECK(NeedsD3D12PortInstall(1, /*xmxReady=*/false));   // CUDA: install port
		CHECK(NeedsD3D12PortInstall(4, /*xmxReady=*/false));   // WMMA: install port
	}

	// ---- UI + env precedence for WMMA queue mode & per-layer benchmark toggle
	{
		using VulkanPolicy::ResolveCoopLayerBench;
		using VulkanPolicy::ResolveWmmaQueuePreference;
		using VulkanPolicy::WmmaQueuePreference;

		// Unset env delegates to UI mode (0=Auto, 1=Compute, 2=Graphics, out-of-range=Auto)
		CHECK(ResolveWmmaQueuePreference(L"", 0) == WmmaQueuePreference::Auto);
		CHECK(ResolveWmmaQueuePreference(L"", 1) == WmmaQueuePreference::ForceCompute);
		CHECK(ResolveWmmaQueuePreference(L"", 2) == WmmaQueuePreference::ForceGraphics);
		CHECK(ResolveWmmaQueuePreference(L"", 99) == WmmaQueuePreference::Auto);
		CHECK(ResolveWmmaQueuePreference(L"", -1) == WmmaQueuePreference::Auto);
		// Explicit env overrides UI mode in both directions
		CHECK(ResolveWmmaQueuePreference(L"1", 1) == WmmaQueuePreference::ForceGraphics);
		CHECK(ResolveWmmaQueuePreference(L"0", 2) == WmmaQueuePreference::ForceCompute);
		CHECK(ResolveWmmaQueuePreference(L"on", 0) == WmmaQueuePreference::ForceGraphics);
		CHECK(ResolveWmmaQueuePreference(L"off", 0) == WmmaQueuePreference::ForceCompute);

		// Per-layer benchmark: unset env uses UI toggle; explicit env overrides UI
		CHECK(!ResolveCoopLayerBench(L"", false));
		CHECK(ResolveCoopLayerBench(L"", true));
		CHECK(ResolveCoopLayerBench(L"1", false));
		CHECK(ResolveCoopLayerBench(L"true", false));
		CHECK(!ResolveCoopLayerBench(L"0", true));
		CHECK(!ResolveCoopLayerBench(L"off", true));
	}

	// ---- RDNA 3 (Gfx11Reg) reg/sAcc A/B mode & per-layer CoopMatLayerWantsReg + crash filter re-arm policy
	{
		using VulkanPolicy::CoopMatLayerWantsReg;
		using VulkanPolicy::Rdna3RegMode;
		using VulkanPolicy::Rdna3RegModeName;
		using VulkanPolicy::ResolveRdna3RegMode;
		using VulkanPolicy::ShouldReinstallCrashFilter;

		// Default / ini / env precedence for RDNA 3 reg mode
		CHECK(ResolveRdna3RegMode(L"", 0, true) == Rdna3RegMode::AllReg);
		CHECK(ResolveRdna3RegMode(L"", 1, true) == Rdna3RegMode::SAcc4);
		CHECK(ResolveRdna3RegMode(L"", 4, true) == Rdna3RegMode::Measured && ResolveRdna3RegMode(L"measured", 0, true) == Rdna3RegMode::Measured);
		CHECK(ResolveRdna3RegMode(L"", 4, false) == Rdna3RegMode::AllSAcc && ResolveRdna3RegMode(L"", 5, true) == Rdna3RegMode::AllReg);
		for (size_t layer = 0u; layer < 17u; ++layer)
			CHECK(VulkanPolicy::CoopMatLayerWantsReg(true, true, false, layer, false, Rdna3RegMode::Measured));
		CHECK(ResolveRdna3RegMode(L"", 2, true) == Rdna3RegMode::SAcc7);
		CHECK(ResolveRdna3RegMode(L"", 3, true) == Rdna3RegMode::AllSAcc);
		CHECK(ResolveRdna3RegMode(L"", 99, true) == Rdna3RegMode::AllReg);
		CHECK(ResolveRdna3RegMode(L"", -1, true) == Rdna3RegMode::AllReg);
		// allowRegOnly=false (XEFG_COOP_MATRIX_RADV_REG=0) always forces AllSAcc
		CHECK(ResolveRdna3RegMode(L"all_reg", 0, false) == Rdna3RegMode::AllSAcc);
		CHECK(ResolveRdna3RegMode(L"sacc4", 1, false) == Rdna3RegMode::AllSAcc);
		// Env overrides ini mode (case-insensitive + trimmed)
		CHECK(ResolveRdna3RegMode(L" sacc4 ", 0, true) == Rdna3RegMode::SAcc4);
		CHECK(ResolveRdna3RegMode(L"SACC7", 0, true) == Rdna3RegMode::SAcc7);
		CHECK(ResolveRdna3RegMode(L"all_reg", 2, true) == Rdna3RegMode::AllReg);
		CHECK(ResolveRdna3RegMode(L"all_sacc", 0, true) == Rdna3RegMode::AllSAcc);
		CHECK(ResolveRdna3RegMode(L"off", 1, true) == Rdna3RegMode::AllSAcc);
		CHECK(ResolveRdna3RegMode(L"invalid", 2, true) == Rdna3RegMode::SAcc7);
		CHECK(std::string(Rdna3RegModeName(Rdna3RegMode::AllReg)) == "all_reg");
		CHECK(std::string(Rdna3RegModeName(Rdna3RegMode::SAcc4)) == "sacc4");
		CHECK(std::string(Rdna3RegModeName(Rdna3RegMode::SAcc7)) == "sacc7");
		CHECK(std::string(Rdna3RegModeName(Rdna3RegMode::AllSAcc)) == "all_sacc");

		// Verify all 17 layers across AllReg, SAcc4, SAcc7, AllSAcc, and Gfx12Reg
		for (size_t i = 0; i < 17u; ++i)
		{
			const bool isFlow = (i >= 11u);
			CHECK(!CoopMatLayerWantsReg(false, true, false, i, isFlow, Rdna3RegMode::AllReg));
			CHECK(CoopMatLayerWantsReg(true, true, false, i, isFlow, Rdna3RegMode::AllReg));
			CHECK(!CoopMatLayerWantsReg(true, true, false, i, isFlow, Rdna3RegMode::AllSAcc));

			const bool isSAcc4 = (i == 5u || i == 6u || i == 8u || i == 10u);
			CHECK(CoopMatLayerWantsReg(true, true, false, i, isFlow, Rdna3RegMode::SAcc4) == !isSAcc4);

			const bool isSAcc7 = isSAcc4 || (i == 4u || i == 9u || i == 14u);
			CHECK(CoopMatLayerWantsReg(true, true, false, i, isFlow, Rdna3RegMode::SAcc7) == !isSAcc7);

			const bool expectedGfx12 = isFlow || (i == 0u || i == 1u || i == 2u || i == 3u || i == 5u);
			CHECK(CoopMatLayerWantsReg(true, false, true, i, isFlow, Rdna3RegMode::AllReg) == expectedGfx12);
		}

		// Crash filter re-arm policy: active when logging OR minidump is enabled; off only when both are disabled
		CHECK(!ShouldReinstallCrashFilter(false, false));
		CHECK(ShouldReinstallCrashFilter(true, false));
		CHECK(ShouldReinstallCrashFilter(false, true));
		CHECK(ShouldReinstallCrashFilter(true, true));
	}

	// ClampSharedDepthMotionSize: small rounding mismatch clamped; large mismatch (e.g. half-res MV) left untouched
	{
		using R = XeFgEnabler::DepthMotionClampResult;
		uint32_t dw = 1488u, dh = 836u, mw = 1485u, mh = 836u;
		CHECK(XeFgEnabler::ClampSharedDepthMotionSize(dw, dh, mw, mh) == R::Clamped);
		CHECK(dw == 1485u && dh == 836u && mw == 1485u && mh == 836u);
		CHECK(XeFgEnabler::ClampSharedDepthMotionSize(dw, dh, mw, mh) == R::Unchanged);
		// 1% tolerance on 4K (30 px <= 38 px) still clamps cleanly.
		uint32_t dw4 = 3840u, dh4 = 2160u, mw4 = 3810u, mh4 = 2160u;
		CHECK(XeFgEnabler::ClampSharedDepthMotionSize(dw4, dh4, mw4, mh4) == R::Clamped);
		CHECK(dw4 == 3810u && mw4 == 3810u);
		// Half-res MV (1280x720 vs 2560x1440) exceeds tolerance -> LargeMismatch, dimensions untouched.
		uint32_t dwHalf = 2560u, dhHalf = 1440u, mwHalf = 1280u, mhHalf = 720u;
		CHECK(XeFgEnabler::ClampSharedDepthMotionSize(dwHalf, dhHalf, mwHalf, mhHalf) == R::LargeMismatch);
		CHECK(dwHalf == 2560u && dhHalf == 1440u && mwHalf == 1280u && mhHalf == 720u);
		// Zero extents are ignored safely.
		uint32_t zw = 0u, zh = 836u, zmw = 1485u, zmh = 836u;
		CHECK(XeFgEnabler::ClampSharedDepthMotionSize(zw, zh, zmw, zmh) == R::Unchanged);
		CHECK(zw == 0u && zmw == 1485u);
		// Silver Palace (1728x972 depth vs 1920x1080 MV): LargeMismatch with depth < mv -> resample depth to MV.
		uint32_t spDw = 1728u, spDh = 972u, spMw = 1920u, spMh = 1080u;
		const auto spClamp = XeFgEnabler::ClampSharedDepthMotionSize(spDw, spDh, spMw, spMh);
		CHECK(spClamp == R::LargeMismatch);
		CHECK(XeFgEnabler::ShouldResampleDepthToMv(spDw, spDh, spMw, spMh, spClamp));
		CHECK(!XeFgEnabler::ShouldResampleDepthToMv(dwHalf, dhHalf, mwHalf, mhHalf, R::LargeMismatch));
		CHECK(!XeFgEnabler::ShouldResampleDepthToMv(1485u, 836u, 1488u, 836u, R::Clamped));
		CHECK(!XeFgEnabler::ShouldResampleDepthToMv(0u, 972u, 1920u, 1080u, R::LargeMismatch));
	}

	// RDNA 4 default graphics queue 0 is scoped to Windows driver (Linux/Proton RADV stays async compute on Auto)
	{
		using namespace VulkanPolicy;
		CHECK(ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::Auto, AmdArch::Rdna4, false));
		CHECK(!ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::Auto, AmdArch::Rdna4, true));
		CHECK(ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::ForceGraphics, AmdArch::Rdna4, true));
		CHECK(!ShouldPreferWmmaGraphicsQueue(WmmaQueuePreference::ForceCompute, AmdArch::Rdna4, false));
	}

	// ResolveQueueHookOriginal: exact vtable match vs overlay-cloned vtable fallback to entries[0].original
	{
		using namespace VulkanPolicy;
		struct FakeEntry { void** vtable = nullptr; int (*original)(int) = nullptr; };
		auto fn0 = +[](int x) { return x + 1; };
		auto fn1 = +[](int x) { return x + 2; };
		void* vt0[2]{};
		void* vt1[2]{};
		void* vtOverlay[2]{};
		FakeEntry entries[2] = { { vt0, fn0 }, { vt1, fn1 } };

		auto r0 = ResolveQueueHookOriginal(entries, 2, vt0);
		CHECK(r0.fn == fn0 && !r0.usedFallback);
		auto r1 = ResolveQueueHookOriginal(entries, 2, vt1);
		CHECK(r1.fn == fn1 && !r1.usedFallback);
		// Unrecognized vtable (e.g. ReShade/overlay cloned hook pointer) falls back to entries[0].original.
		auto rFb = ResolveQueueHookOriginal(entries, 2, vtOverlay);
		CHECK(rFb.fn == fn0 && rFb.usedFallback);
		// Empty table returns nullptr cleanly.
		auto rEmpty = ResolveQueueHookOriginal(entries, 0, vtOverlay);
		CHECK(rEmpty.fn == nullptr && !rEmpty.usedFallback);
	}

	// 4-slot Vulkan HUD readback ring: polls oldest slot (about to be overwritten), never the just-written slot
	{
		using namespace VulkanPolicy;
		CHECK(!CanPollVkHudReadback(0u));
		CHECK(!CanPollVkHudReadback(3u));
		CHECK(CanPollVkHudReadback(4u));
		for (uint64_t f = 4u; f <= 20u; ++f)
		{
			const uint32_t pollSlot = VkHudReadbackPollSlot(f);
			const uint32_t lastWrittenSlot = VkHudReadbackWriteSlot(f);
			const uint32_t nextWriteSlot = VkHudReadbackWriteSlot(f + 1u);
			CHECK(pollSlot == nextWriteSlot);
			CHECK(pollSlot != lastWrittenSlot);
		}
	}

	// ShouldEnableWmmaGpuBench: OFF by default; opt-in via env=1, WMMA GPU bench menu toggle, GPU Profiler, or Per-layer AI timing
	{
		using namespace VulkanPolicy;
		CHECK(!ShouldEnableWmmaGpuBench(L"", false, false, L"", false));
		CHECK(ShouldEnableWmmaGpuBench(L"", true, false, L"", false));
		CHECK(ShouldEnableWmmaGpuBench(L"", false, true, L"", false));
		CHECK(ShouldEnableWmmaGpuBench(L"1", false, false, L"", false));
		CHECK(!ShouldEnableWmmaGpuBench(L"0", true, true, L"", false));
		CHECK(ShouldEnableWmmaGpuBench(L"", false, false, L"1", false));
		CHECK(ShouldEnableWmmaGpuBench(L"", false, false, L"", true));
	}

	
	// xvk_device epoch target, monotonic host timeline signal, and ForgetWaits barrier
	{
		using namespace VulkanPolicy;
		CHECK(DeferDestroyTargetEpoch(0, false) == 0);
		CHECK(DeferDestroyTargetEpoch(0, true) == 1);
		CHECK(DeferDestroyTargetEpoch(42, false) == 42);
		CHECK(DeferDestroyTargetEpoch(42, true) == 43);
		CHECK(DeferDestroyTargetEpoch(0, false, true) == 1);
		CHECK(DeferDestroyTargetEpoch(42, false, true) == 43);
		CHECK(DeferDestroyTargetEpoch(42, true, true) == 43);

		uint64_t hostSignaled = 0;
		CHECK(!ShouldSignalMonotonicTimeline(0, 0, hostSignaled));
		CHECK(hostSignaled == 0);
		CHECK(ShouldSignalMonotonicTimeline(5, 3, hostSignaled));
		CHECK(hostSignaled == 5);
		CHECK(!ShouldSignalMonotonicTimeline(5, 3, hostSignaled));
		CHECK(!ShouldSignalMonotonicTimeline(4, 3, hostSignaled));
		CHECK(!ShouldSignalMonotonicTimeline(6, 7, hostSignaled));
		CHECK(hostSignaled == 5);
		CHECK(ShouldSignalMonotonicTimeline(8, 7, hostSignaled));
		CHECK(hostSignaled == 8);

		CHECK(WaiterCycleCleared(false, 10, 10));
		CHECK(!WaiterCycleCleared(true, 10, 10));
		CHECK(WaiterCycleCleared(true, 11, 10));
	}


	// SelectCoopMatWorkgroupSize (tileH < 16 & Flow must never select 256) and BilateralGridSpan (64px edge seam fix)
	{
		using namespace VulkanPolicy;
		CHECK(SelectCoopMatWorkgroupSize(false, 8u, 32u, false, true, false, 0u) == 128u);
		CHECK(SelectCoopMatWorkgroupSize(false, 8u, 32u, true, false, false, 0u) == 128u);
		CHECK(SelectCoopMatWorkgroupSize(true, 16u, 32u, false, true, false, 0u) == 128u);
		CHECK(SelectCoopMatWorkgroupSize(false, 16u, 64u, false, true, false, 0u) == 128u);
		CHECK(SelectCoopMatWorkgroupSize(false, 16u, 16u, false, true, false, 0u) == 128u);
		CHECK(SelectCoopMatWorkgroupSize(false, 16u, 32u, true, false, true, 6u) == 128u);
		CHECK(SelectCoopMatWorkgroupSize(false, 16u, 32u, true, false, true, 0u) == 256u);
		CHECK(SelectCoopMatWorkgroupSize(false, 16u, 32u, false, true, false, 6u) == 256u);
		CHECK(SelectCoopMatWorkgroupSize(false, 16u, 32u, false, false, false, 0u) == 128u);

		CHECK((BilateralGridSpan(-1, 15) == std::pair<int, int>{ 0, 0 }));
		CHECK((BilateralGridSpan(0, 15) == std::pair<int, int>{ 0, 1 }));
		CHECK((BilateralGridSpan(13, 15) == std::pair<int, int>{ 13, 14 }));
		CHECK((BilateralGridSpan(14, 15) == std::pair<int, int>{ 14, 14 }));
	}

	// What Windows' log says of the graphics driver, as one line
	{
		using namespace DriverEvents;
		CHECK(Query({ L"Display", L"nvlddmkm" }, 15000u) == L"*[System[Provider[@Name='Display' or @Name='nvlddmkm'] and TimeCreated[timediff(@SystemTime) <= 15000]]]");
		const std::string nv = Line("<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><Provider Name='nvlddmkm'/><EventID Qualifiers='49322'>153</EventID>"
			"<Level>2</Level><TimeCreated SystemTime='2027-01-02T03:04:05.1234567Z'/><Computer>private</Computer><Security UserID='S-1-5'/></System><EventData>"
			"<Data>\\Device\\Video3</Data><Data/><Data Name='why'>a &lt;reset&gt;\r\n&amp;lt;</Data><Binary>00</Binary></EventData></Event>");
		CHECK(nv == "2027-01-02T03:04:05 UTC, nvlddmkm 153: \\Device\\Video3; a <reset>  &lt;");
		CHECK(nv.find("private") == std::string::npos && nv.find("S-1-5") == std::string::npos);
		CHECK(Line("<Provider Name=\"Display\"/><EventID>4101</EventID><EventData><Data>nvlddmkm</Data></EventData>") ==
			"? UTC, Display 4101 (the driver stopped answering, and Windows started it again): nvlddmkm");
		CHECK(Line("") == "? UTC, ? ?" && Line("<Provider Name='/><EventID>2") == "? UTC, ? ?" && Line("<EventIDs>7</EventIDs>") == "? UTC, ? ?");
		std::string much = "<EventData><Data>";
		for (int i = 0; i < 400; ++i)
			much += "\xC3\xA9";
		const std::string cut = Line(much + "</Data></EventData>");
		CHECK(cut.size() <= 400u && cut.size() >= 399u && cut.ends_with("\xC3\xA9"));
	}

	// ClassifyIntelArch (Meteor Lake / Arrow Lake-U/S no-XMX, Arrow Lake-H Xe-LPG+ XMX, Alchemist DG2, Battlemage/Lunar Lake Xe2, Panther Lake Xe3)
	{
		using namespace VulkanPolicy;
		CHECK(ClassifyIntelArch(0x10DEu, 0x2484u, "NVIDIA GeForce RTX 3070") == IntelArch::Unknown);
		// Xe-LPG without XMX (Meteor Lake + Arrow Lake-U/S)
		CHECK(ClassifyIntelArch(0x8086u, 0x7D55u, "Intel(R) Arc(TM) Graphics") == IntelArch::NoXmxIgpu);
		CHECK(ClassifyIntelArch(0x8086u, 0x7D45u, "Intel Graphics") == IntelArch::NoXmxIgpu);
		CHECK(ClassifyIntelArch(0x8086u, 0x7D60u, "Intel(R) Arc(TM) Graphics") == IntelArch::NoXmxIgpu);
		CHECK(ClassifyIntelArch(0x8086u, 0x7D41u, "Intel(R) Graphics") == IntelArch::NoXmxIgpu);
		CHECK(ClassifyIntelArch(0x8086u, 0x7D67u, "Intel(R) Graphics") == IntelArch::NoXmxIgpu);
		CHECK(ClassifyIntelArch(0x8086u, 0x0000u, "Intel(R) Meteor Lake Graphics") == IntelArch::NoXmxIgpu);
		// Arrow Lake-H (Xe-LPG+ WITH XMX: Arc 140T / 130T)
		CHECK(ClassifyIntelArch(0x8086u, 0x7D51u, "Intel(R) Arc(TM) 140T GPU") == IntelArch::XeLpgPlus);
		CHECK(ClassifyIntelArch(0x8086u, 0x7DD1u, "Intel(R) Arc(TM) 130T GPU") == IntelArch::XeLpgPlus);
		// Alchemist DG2, Battlemage/Lunar Lake Xe2, Panther Lake Xe3 by PCI ID
		CHECK(ClassifyIntelArch(0x8086u, 0x56A0u, "Intel(R) Arc(TM) A770 Graphics") == IntelArch::AlchemistDg2);
		CHECK(ClassifyIntelArch(0x8086u, 0x56A5u, "Intel(R) Arc(TM) A380 Graphics") == IntelArch::AlchemistDg2);
		CHECK(ClassifyIntelArch(0x8086u, 0xE20Bu, "Intel(R) Arc(TM) B580 Graphics") == IntelArch::BattlemageXe2);
		CHECK(ClassifyIntelArch(0x8086u, 0x64A0u, "Intel(R) Arc(TM) 140V GPU") == IntelArch::BattlemageXe2);
		CHECK(ClassifyIntelArch(0x8086u, 0xB080u, "Intel Panther Lake") == IntelArch::Xe3);
		CHECK(ClassifyIntelArch(0x8086u, 0x4680u, "Intel(R) UHD Graphics 770") == IntelArch::Unknown);
		// Name-only fallback (unknown PCI ID 0x0000) with real "(R)" / "(TM)" driver strings
		CHECK(ClassifyIntelArch(0x8086u, 0x0000u, "Intel(R) Arc(TM) A770 Graphics") == IntelArch::AlchemistDg2);
		CHECK(ClassifyIntelArch(0x8086u, 0x0000u, "Intel(R) Arc(TM) B580 Graphics") == IntelArch::BattlemageXe2);
		CHECK(ClassifyIntelArch(0x8086u, 0x0000u, "Intel(R) Arc(TM) 140V GPU") == IntelArch::BattlemageXe2);
		CHECK(ClassifyIntelArch(0x8086u, 0x0000u, "Intel(R) Arc(TM) 140T GPU") == IntelArch::XeLpgPlus);
		CHECK(ClassifyIntelArch(0x8086u, 0x0000u, "Intel(R) Arc(TM) 130T GPU") == IntelArch::XeLpgPlus);

		for (const IntelArch with : { IntelArch::AlchemistDg2, IntelArch::XeLpgPlus, IntelArch::BattlemageXe2, IntelArch::Xe3 })
			CHECK(HasMatrixUnits(with));
		CHECK(!HasMatrixUnits(IntelArch::NoXmxIgpu) && !HasMatrixUnits(IntelArch::Unknown));

		CHECK(std::string_view(IntelArchName(IntelArch::NoXmxIgpu)) == "intel_no_xmx_igpu");
		CHECK(std::string_view(IntelArchName(IntelArch::AlchemistDg2)) == "intel_dg2");
		CHECK(std::string_view(IntelArchName(IntelArch::XeLpgPlus)) == "intel_xelpg_plus");
		CHECK(std::string_view(IntelArchName(IntelArch::BattlemageXe2)) == "intel_xe2");
		CHECK(std::string_view(IntelArchName(IntelArch::Xe3)) == "intel_xe3");
		CHECK(std::string_view(IntelArchName(IntelArch::Unknown)) == "unknown");

		CHECK(DescribeCoopMatrix("intel_no_xmx_igpu").find("XMX") != std::string::npos);
		CHECK(DescribeCoopMatrix("no_subgroup_size_control").find("SIMD16") != std::string::npos);
	}

	// v16r1: Conditional DX12 command-list device-mismatch unwrap policy (ReShade 6.8 + RenoDX startup safety)
	{
		using namespace XeFgEnabler;
		// Fast path: matching device never attempts unwrap
		CHECK(!ShouldAttemptCmdListUnwrap(true, true, true, true));
		// Missing pointers or failed GetDevice never attempt unwrap
		CHECK(!ShouldAttemptCmdListUnwrap(false, true, true, false));
		CHECK(!ShouldAttemptCmdListUnwrap(true, false, true, false));
		CHECK(!ShouldAttemptCmdListUnwrap(true, true, false, false));
		// Mismatched device with valid pointers and successful GetDevice attempts unwrap
		CHECK(ShouldAttemptCmdListUnwrap(true, true, true, false));

		// Adoption gate: adopt unwrapped list ONLY if non-null, GetDevice succeeded, and device matches
		CHECK(ShouldUseUnwrappedCmdList(true, true, true));
		CHECK(!ShouldUseUnwrappedCmdList(false, true, true));
		CHECK(!ShouldUseUnwrappedCmdList(true, false, true));
		CHECK(!ShouldUseUnwrappedCmdList(true, true, false));
	}

	// v16r1: Opt-in Vulkan-only MFG 3x+ source pacing (OFF by default, <= 4% budget, yields on FIFO/hitch/steady/X2)
	{
		using namespace VulkanPolicy;
		const uint64_t ms = 1'000'000ull;
		auto completeX3Presents = [&](PresentPacer& pacer, uint64_t batchT, bool fifo) {
			for (uint32_t s = 0; s < 3u; ++s)
				pacer.ComputePresentWaitNs(batchT + s * (4 * ms), fifo);
		};

		// 1) Default OFF: never emits source wait even under strong X3 alternation
		{
			PresentPacer p;
			CHECK(!p.sourcePacingEnabled);
			uint64_t t = 4'000'000'000ull;
			for (int i = 0; i < 6; ++i)
			{
				p.OnBatchStart(t, 2u);
				CHECK(p.TakeSourceWaitNs() == 0);
				completeX3Presents(p, t, false);
				t += 16 * ms;
			}
			for (int i = 0; i < 10; ++i)
			{
				p.OnBatchStart(t, 2u);
				CHECK(p.TakeSourceWaitNs() == 0);
				completeX3Presents(p, t, false);
				t += (i % 2 == 0) ? (14 * ms) : (19 * ms);
			}
			CHECK(p.alternationActive);
		}

		// 2) Enabled on steady cadence: stays completely idle (0 ns)
		{
			PresentPacer p;
			p.SetSourcePacingEnabled(true);
			uint64_t t = 4'000'000'000ull;
			for (int i = 0; i < 12; ++i)
			{
				p.OnBatchStart(t, 2u);
				CHECK(p.TakeSourceWaitNs() == 0);
				completeX3Presents(p, t, false);
				t += 16 * ms;
			}
		}

		// 3) Enabled on X2 (count == 1) with alternation: stays completely idle (0 ns)
		{
			PresentPacer p;
			p.SetSourcePacingEnabled(true);
			uint64_t t = 4'000'000'000ull;
			for (int i = 0; i < 6; ++i)
			{
				p.OnBatchStart(t, 1u);
				CHECK(p.TakeSourceWaitNs() == 0);
				p.ComputePresentWaitNs(t, false);
				p.ComputePresentWaitNs(t + 7 * ms, false);
				t += 16 * ms;
			}
			for (int i = 0; i < 10; ++i)
			{
				p.OnBatchStart(t, 1u);
				CHECK(p.TakeSourceWaitNs() == 0);
				p.ComputePresentWaitNs(t, false);
				p.ComputePresentWaitNs(t + 7 * ms, false);
				t += (i % 2 == 0) ? (14 * ms) : (19 * ms);
			}
		}

		// 4) Enabled on X3 (count == 2) with persistent 14ms/19ms alternation around 16ms baseline:
		//    pads ONLY short frames, strictly <= 4% EMA and <= 2.5 ms, no runaway EMA drift, yields on FIFO/hitch, relaxes on steady
		{
			PresentPacer p;
			p.SetSourcePacingEnabled(true);
			uint64_t t = 4'000'000'000ull;
			for (int i = 0; i < 6; ++i)
			{
				p.OnBatchStart(t, 2u);
				CHECK(p.TakeSourceWaitNs() == 0);
				completeX3Presents(p, t, false);
				t += 16 * ms;
			}
			uint32_t shortPacedCount = 0;
			uint32_t longPacedCount = 0;
			for (int i = 0; i < 24; ++i)
			{
				const bool isShort = (i > 0) && ((i % 2) == 1);
				p.OnBatchStart(t, 2u);
				const uint64_t w = p.TakeSourceWaitNs();
				CHECK(p.PendingSourceWaitNs() == 0); // consumed once
				if (w > 0)
				{
					CHECK(w <= (p.emaBatchNs * PresentPacer::SourceMaxWaitNum) / PresentPacer::SourceMaxWaitDen);
					CHECK(w <= PresentPacer::MaxSourceWaitNs);
					if (isShort)
						++shortPacedCount;
					else
						++longPacedCount;
				}
				completeX3Presents(p, t + w, false);
				// Simulate real wall clock advancing by both the source wait and the next frame's render delta
				t += w + ((i % 2 == 0) ? (14 * ms) : (19 * ms));
			}
			CHECK(shortPacedCount >= 6u);
			CHECK(longPacedCount == 0u);
			// Verify EMA stayed anchored near 16-17 ms (no runaway upward drift from our own sleep)
			CHECK(p.emaBatchNs >= 14 * ms && p.emaBatchNs <= 18 * ms);

			// 5) V-Sync FIFO immediately suppresses source pacing
			completeX3Presents(p, t, true);
			p.OnBatchStart(t, 2u);
			CHECK(p.TakeSourceWaitNs() == 0);
			t += 14 * ms;
			p.OnBatchStart(t, 2u);
			CHECK(p.TakeSourceWaitNs() == 0);

			// 6) Turning FIFO back off and feeding steady 16ms frames relaxes source pacing back to 0
			completeX3Presents(p, t, false);
			for (int i = 0; i < 14; ++i)
			{
				t += 16 * ms;
				p.OnBatchStart(t, 2u);
				completeX3Presents(p, t, false);
			}
			CHECK(!p.alternationActive);
			CHECK(p.TakeSourceWaitNs() == 0);

			// 7) OnPaused clears pending source wait cleanly
			p.OnPaused();
			CHECK(p.PendingSourceWaitNs() == 0);
			CHECK(p.lastSourceWaitNs == 0);
		}
	}

	// Intel native XMX model selection: never force OverrideModel(17) so libxess_fg.dll can pick 2x vs MFG.
	{
		constexpr int32_t kNativeXmxModel = 17;
		CHECK(!VulkanPolicy::ShouldOverrideXeFGModel(17, kNativeXmxModel));
		CHECK(VulkanPolicy::ShouldOverrideXeFGModel(16, kNativeXmxModel));
		CHECK(VulkanPolicy::ShouldOverrideXeFGModel(18, kNativeXmxModel));
	}

	// WMMA <-> XMX Port context replacement key: toggling the D3D12->Vulkan WMMA bridge must change Settings.
	{
		const bool wmmaActive = VulkanPolicy::ShouldUseWmmaBridgeForSettings(true, true);
		const bool xmxPort = VulkanPolicy::ShouldUseWmmaBridgeForSettings(false, true);
		const bool wmmaUnavailable = VulkanPolicy::ShouldUseWmmaBridgeForSettings(true, false);
		const bool nativeD3d12 = VulkanPolicy::ShouldUseWmmaBridgeForSettings(false, false);
		CHECK(wmmaActive);
		CHECK(!xmxPort);
		CHECK(!wmmaUnavailable);
		CHECK(!nativeD3d12);
		// WMMA -> XMX Port and XMX Port -> WMMA produce distinct Settings keys (triggering clean ResetContext + recreate)
		CHECK(wmmaActive != xmxPort);
		// Non-WMMA paths (e.g. XMX Port <-> CUDA) both stay false (no unnecessary context recreation)
		CHECK(xmxPort == nativeD3d12);
	}

	// Intel native XMX (models 15/17) init cap & direct-output policy
	{
		constexpr int32_t kNativeXmxModel = 17;
		CHECK(VulkanPolicy::IntelNativeMaxInterpolatedFrames(17, kNativeXmxModel, 5u, 0u) == 5u);
		CHECK(VulkanPolicy::IntelNativeMaxInterpolatedFrames(17, kNativeXmxModel, 5u, 1u) == 1u);
		CHECK(VulkanPolicy::IntelNativeMaxInterpolatedFrames(17, kNativeXmxModel, 5u, 3u) == 3u);
		CHECK(VulkanPolicy::IntelNativeMaxInterpolatedFrames(17, kNativeXmxModel, 5u, 5u) == 5u);
		CHECK(VulkanPolicy::IntelNativeMaxInterpolatedFrames(17, kNativeXmxModel, 5u, 9u) == 5u);
		// Effective frame-count clamp separation: context cap must NOT trigger vramClamped
		{
			const auto dCap = VulkanPolicy::ResolveEffectiveFrameCount(4u, 4u, 3u);
			CHECK(dCap.effectiveCount == 3u);
			CHECK(!dCap.vramClamped);
			CHECK(dCap.contextCapClamped);

			const auto dVram = VulkanPolicy::ResolveEffectiveFrameCount(4u, 1u, 5u);
			CHECK(dVram.effectiveCount == 1u);
			CHECK(dVram.vramClamped);
			CHECK(!dVram.contextCapClamped);

			const auto dBoth = VulkanPolicy::ResolveEffectiveFrameCount(5u, 2u, 3u);
			CHECK(dBoth.effectiveCount == 2u);
			CHECK(dBoth.vramClamped);
			CHECK(!dBoth.contextCapClamped);

			const auto dNone = VulkanPolicy::ResolveEffectiveFrameCount(5u, 5u, 5u);
			CHECK(dNone.effectiveCount == 5u);
			CHECK(!dNone.vramClamped);
			CHECK(!dNone.contextCapClamped);
		}
		CHECK(VulkanPolicy::IntelNativeMaxInterpolatedFrames(16, kNativeXmxModel, 5u, 0u) == 5u);
		CHECK(VulkanPolicy::IntelNativeMaxInterpolatedFrames(18, kNativeXmxModel, 5u, 1u) == 5u);
		CHECK(!VulkanPolicy::ShouldPatchMaxInterpolatedFrames(1u));
		CHECK(!VulkanPolicy::ShouldPatchMaxInterpolatedFrames(3u));
		CHECK(VulkanPolicy::ShouldPatchMaxInterpolatedFrames(4u));
		CHECK(VulkanPolicy::ShouldPatchMaxInterpolatedFrames(5u));
		CHECK(!VulkanPolicy::AllowDirectOutputForModel(17, kNativeXmxModel, false));
		CHECK(VulkanPolicy::AllowDirectOutputForModel(17, kNativeXmxModel, true));
		CHECK(VulkanPolicy::AllowDirectOutputForModel(16, kNativeXmxModel, false));
		CHECK(VulkanPolicy::AllowDirectOutputForModel(18, kNativeXmxModel, false));
	}

	// Flow LDS buffering A/B mode (default off = double/double, 3 single-buffer levels)
	{
		using M = VulkanPolicy::FlowLdsMode;
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"") == M::Double);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"0") == M::Double);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L" off ") == M::Double);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"DOUBLE") == M::Double);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"default") == M::Double);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"invalid") == M::Double);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"1") == M::SingleWin);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L" sw ") == M::SingleWin);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"SINGLE_WIN") == M::SingleWin);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"win") == M::SingleWin);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"2") == M::SingleWsm);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"swgt") == M::SingleWsm);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"single_wsm") == M::SingleWsm);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"WEIGHT") == M::SingleWsm);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"3") == M::SingleBoth);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"ss") == M::SingleBoth);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"single_both") == M::SingleBoth);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"SINGLE") == M::SingleBoth);
		CHECK(VulkanPolicy::ParseFlowLdsMode(L"both") == M::SingleBoth);
		CHECK(std::string_view(VulkanPolicy::FlowLdsModeName(M::Double)) == "double");
		CHECK(std::string_view(VulkanPolicy::FlowLdsModeName(M::SingleWin)) == "single_win");
		CHECK(std::string_view(VulkanPolicy::FlowLdsModeName(M::SingleWsm)) == "single_wsm");
		CHECK(std::string_view(VulkanPolicy::FlowLdsModeName(M::SingleBoth)) == "single_both");
		CHECK(std::wstring_view(VulkanPolicy::FlowLdsSubdir(M::Double)) == L"");
		CHECK(std::wstring_view(VulkanPolicy::FlowLdsSubdir(M::SingleWin)) == L"flow_sw");
		CHECK(std::wstring_view(VulkanPolicy::FlowLdsSubdir(M::SingleWsm)) == L"flow_swgt");
		CHECK(std::wstring_view(VulkanPolicy::FlowLdsSubdir(M::SingleBoth)) == L"flow_ss");
		CHECK(VulkanPolicy::GetFlowLdsMode() == M::Double);
		VulkanPolicy::SetFlowLdsMode(M::SingleWin);
		CHECK(VulkanPolicy::GetFlowLdsMode() == M::SingleWin);
		VulkanPolicy::SetFlowLdsMode(M::SingleWsm);
		CHECK(VulkanPolicy::GetFlowLdsMode() == M::SingleWsm);
		VulkanPolicy::SetFlowLdsMode(M::SingleBoth);
		CHECK(VulkanPolicy::GetFlowLdsMode() == M::SingleBoth);
		VulkanPolicy::SetFlowLdsMode(static_cast<M>(99));
		CHECK(VulkanPolicy::GetFlowLdsMode() == M::Double);
	}

	// v17r6/v17r12: two-phase WMMA -> native D3D12 exit (exitWaitFrames + createDelayFrames + timeout) & full queue+ring drain gate.
	{
		CHECK(VulkanPolicy::WmmaExitWaitFrames(true, false) == VulkanPolicy::kWmmaExitMinWaitFrames);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(true, false) == 2u);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(true, false, false) == 2u);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(true, false, true) == 0u); // XEFG_WMMA_EXIT_SYNC=1 A/B toggle
		CHECK(VulkanPolicy::WmmaExitWaitFrames(false, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(false, true, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(true, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(true, true, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(false, false) == 0u);
		CHECK(VulkanPolicy::WmmaExitWaitFrames(false, false, true) == 0u);

		CHECK(VulkanPolicy::WmmaExitCreateDelayFrames(true, false) == VulkanPolicy::kWmmaExitCreateDelayFrames);
		CHECK(VulkanPolicy::WmmaExitCreateDelayFrames(true, false) == 2u);
		CHECK(VulkanPolicy::WmmaExitCreateDelayFrames(false, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitCreateDelayFrames(true, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitCreateDelayFrames(false, false) == 0u);
		CHECK(VulkanPolicy::WmmaExitContextCreateDelayFrames(true, false) == 2u);
		CHECK(VulkanPolicy::WmmaExitContextCreateDelayFrames(false, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitContextCreateDelayFrames(true, true) == 0u);
		CHECK(VulkanPolicy::WmmaExitContextCreateDelayFrames(false, false) == 0u);

		// Phase 1 quiescence wait decisions (mandatory 2s timeout + min 2 frames when quiescent):
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(0u, 0ull, true) == VulkanPolicy::WmmaExitWaitAction::Wait);
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(1u, 16ull, true) == VulkanPolicy::WmmaExitWaitAction::Wait);
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(2u, 32ull, false) == VulkanPolicy::WmmaExitWaitAction::Wait);
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(2u, 32ull, true) == VulkanPolicy::WmmaExitWaitAction::ProceedQuiescent);
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(5u, 100ull, true) == VulkanPolicy::WmmaExitWaitAction::ProceedQuiescent);
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(1u, 1999ull, false) == VulkanPolicy::WmmaExitWaitAction::Wait);
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(1u, 2000ull, false) == VulkanPolicy::WmmaExitWaitAction::ProceedTimeout);
		CHECK(VulkanPolicy::EvaluateWmmaExitWait(0u, 2500ull, false) == VulkanPolicy::WmmaExitWaitAction::ProceedTimeout);

		CHECK(VulkanPolicy::CanDestroyWmmaContextOnReset(true, true));
		CHECK(!VulkanPolicy::CanDestroyWmmaContextOnReset(true, false));
		CHECK(!VulkanPolicy::CanDestroyWmmaContextOnReset(false, true));
		CHECK(!VulkanPolicy::CanDestroyWmmaContextOnReset(false, false));

		// v17r13: D3D12 dot4/Wave64 requires Shader Model 6.6 (0x66).
		CHECK(!VulkanPolicy::SupportsD3D12Dot4ShaderModel(0x00u));
		CHECK(!VulkanPolicy::SupportsD3D12Dot4ShaderModel(0x65u));
		CHECK(VulkanPolicy::SupportsD3D12Dot4ShaderModel(0x66u));
		CHECK(VulkanPolicy::SupportsD3D12Dot4ShaderModel(0x68u));

		// v17r13: 90% minimum spacing floor prevents catch-up burst compression after mild delay.
		{
			VulkanPolicy::PresentPacer p;
			const uint64_t ms = 1'000'000ull;
			// Establish clean 30ms real-frame cadence with 2 generated frames (3 presents/batch).
			p.OnBatchStart(100 * ms, 2);
			(void)p.ComputePresentWaitNs(100 * ms, false);
			(void)p.ComputePresentWaitNs(110 * ms, false);
			(void)p.ComputePresentWaitNs(120 * ms, false);
			p.OnBatchStart(130 * ms, 2);
			(void)p.ComputePresentWaitNs(130 * ms, false);
			(void)p.ComputePresentWaitNs(140 * ms, false);
			(void)p.ComputePresentWaitNs(150 * ms, false);
			p.OnBatchStart(160 * ms, 2);
			CHECK(!p.skipBatch);
			CHECK(p.targetStepNs >= 8 * ms);
			const uint64_t step = p.targetStepNs;
			const uint64_t minSpacing = (step * 9ull) / 10ull;
			// Slot 0 presents at 160ms; slot 1 arrives 5ms late (wait == 0, re-anchors lastPresentNs).
			CHECK(p.ComputePresentWaitNs(160 * ms, false) == 0ull);
			const uint64_t slot1LateNs = 160 * ms + step + 5 * ms;
			CHECK(p.ComputePresentWaitNs(slot1LateNs, false) == 0ull);
			// Slot 2 arrives 1ms later: raw slotDeadline (160ms + 2*step) is only (step - 6ms) away,
			// but the 90% floor enforces minSpacing - 1ms so output is never compressed into a burst.
			const uint64_t w2 = p.ComputePresentWaitNs(slot1LateNs + 1 * ms, false);
			CHECK(w2 == minSpacing - 1 * ms);
			CHECK(w2 > step - 6 * ms);
		}
	}

	// v17r7: Intel native XMX (model 17) routes COMPUTE command lists through fence-synchronized DIRECT queue
	{
		CHECK(VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(17, 17, true, false, false, false, false));
		CHECK(!VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(17, 17, false, false, false, false, false));
		CHECK(!VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(17, 17, true, false, false, true, false));
		CHECK(!VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(17, 17, true, true, false, false, false));
		CHECK(!VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(17, 17, true, false, true, false, false));
		CHECK(!VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(16, 17, true, false, false, false, false));
		CHECK(VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(16, 17, true, false, false, false, true));
		CHECK(!VulkanPolicy::ShouldUseIntelNativeDirectQueueBridge(16, 17, false, false, false, false, true));
	}

	// v17r8: D3D12 cs_6_6 dot4 Wave64 override selection (RDNA 3 default Wave64, RDNA 2 Wave32/Split/Wave64, RDNA 4 opt-in)
	{
		using M = VulkanPolicy::Dot4OverrideMode;
		using A = VulkanPolicy::AmdArch;
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna2, false, false, false, false) == M::Wave32);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna2, true, false, false, false) == M::None);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna2, false, true, false, false) == M::Wave32Split);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna2, false, false, true, false) == M::Wave64);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna2, false, false, true, true) == M::Wave32);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna3, false, false, false, false) == M::Wave64);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna3, false, false, false, true) == M::None);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna4, false, false, false, false) == M::None);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Rdna4, false, false, true, false) == M::Wave64);
		CHECK(VulkanPolicy::SelectD3D12Dot4OverrideMode(A::Unknown, false, false, true, false) == M::None);

		// RDNA 3 iGPU detection and D3D12 dot4 preference over Vulkan WMMA bridge
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x15BFu, "AMD Radeon 780M Graphics", false));
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x15BFu, "AMD Radeon 780M Graphics (RADV PHOENIX)", true));
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x15C8u, "AMD Radeon 760M Graphics", false));
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x150Eu, "AMD Radeon 890M Graphics", false));
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x1586u, "AMD Radeon 8060S Graphics", false));
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x1114u, "AMD Radeon 860M Graphics", false));
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x0000u, "AMD Radeon Graphics (RADV GFX1103_R1)", false));
		CHECK(VulkanPolicy::IsRdna3Igpu(0x1002u, 0x15BFu, std::wstring_view(L"AMD Radeon 780M Graphics"), true));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x1002u, 0x744Cu, "AMD Radeon RX 7900 XTX", false));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x1002u, 0x744Cu, "AMD Radeon RX 7900 XTX", true));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x1002u, 0x747Eu, "AMD Radeon RX 7800 XT", false));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x1002u, 0x1681u, "AMD Radeon 680M Graphics", true));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x1002u, 0x7550u, "AMD Radeon RX 9070 XT", false));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x8086u, 0x15BFu, "Intel Arc", true));
		CHECK(!VulkanPolicy::IsRdna3Igpu(0x10DEu, 0x2684u, "NVIDIA GeForce RTX 4090", false));

		CHECK(VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(A::Rdna2, false, false));
		CHECK(VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(A::Rdna2, false, true));
		CHECK(VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(A::Rdna3, true, false));
		CHECK(!VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(A::Rdna3, true, true));
		CHECK(!VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(A::Rdna3, false, false));
		CHECK(!VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(A::Rdna4, false, false));
		CHECK(!VulkanPolicy::PreferD3D12Dot4OverVulkanBridge(A::Unknown, true, false));

		// v17r15: D3D12 64-DWORD Root Signature ceiling (62-DWORD safe budget; 63 can fail on RTX 3070)
		CHECK(VulkanPolicy::CalcD3D12RootSignatureDwords(4u, 1u) == 5u);
		CHECK(VulkanPolicy::CalcD3D12RootSignatureDwords(61u, 1u) == 62u);
		CHECK(VulkanPolicy::CalcD3D12RootSignatureDwords(60u, 1u, 1u) == 63u);
		CHECK(VulkanPolicy::IsSafeD3D12RootSignatureBudget(61u, 1u));
		CHECK(!VulkanPolicy::IsSafeD3D12RootSignatureBudget(62u, 1u));
		CHECK(!VulkanPolicy::IsSafeD3D12RootSignatureBudget(63u, 1u));
		CHECK(!VulkanPolicy::IsSafeD3D12RootSignatureBudget(60u, 1u, 1u));

		// v17r29: Native D3D12 WMMA backend selection & cascade ordering
		// RDNA 4: SM 6.10 LinAlg (Wave64) -> AMD Driver Ext -> None (Vulkan bridge)
		// RDNA 3: AMD Driver Ext (RDNA 3 layout) -> None (Vulkan bridge)
		using NB = VulkanPolicy::D3D12NativeWmmaBackend;
		CHECK(!VulkanPolicy::SupportsD3D12LinAlgShaderModel(0x66u));
		CHECK(!VulkanPolicy::SupportsD3D12LinAlgShaderModel(0x69u));
		CHECK(VulkanPolicy::SupportsD3D12LinAlgShaderModel(0x6Au));
		// v17r38: native D3D12 wmma_gpu_bench slot summing (1 MHz ticks -> 1 tick = 0.001 ms)
		{
			const uint64_t ok2[4] = { 1000u, 1500u, 9000u, 9700u };
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(ok2, 2u, 2u, 0u, 1000000u) > 1.199f);
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(ok2, 2u, 2u, 0u, 1000000u) < 1.201f);
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(ok2, 1u, 2u, 0u, 1000000u) < 0.0f);   // incomplete batch
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(ok2, 2u, 2u, 9700u, 1000000u) < 0.0f); // stale (already consumed)
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(ok2, 2u, 2u, 0u, 0u) < 0.0f);          // no frequency
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(nullptr, 1u, 1u, 0u, 1000000u) < 0.0f);
			const uint64_t unresolved[2] = { 0u, 0u };
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(unresolved, 1u, 1u, 0u, 1000000u) < 0.0f);
			const uint64_t backwards[2] = { 5000u, 4000u };
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(backwards, 1u, 1u, 0u, 1000000u) < 0.0f);
			const uint64_t mixedAge[4] = { 9000u, 9700u, 1000u, 1500u };                       // pair 1 left from an older batch
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(mixedAge, 2u, 2u, 0u, 1000000u) < 0.0f);
			const uint64_t huge[2] = { 1u, 2000000000u };                                       // 2000 s -> implausible
			CHECK(VulkanPolicy::SumNativeExecBenchSlotMs(huge, 1u, 1u, 0u, 1000000u) < 0.0f);
		}
		// v17r52: Auto (-1) = RDNA 3 & RDNA 4 ON (primary under WMMA); UI 0/1 explicit; env off beats everything, env on / _LINALG / _AMD_EXT force on
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, -1, false, false, false, false));
		CHECK(!VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, 0, false, false, false, false));
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, 1, false, false, false, false));
		CHECK(!VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, 1, false, true, false, false));
		CHECK(!VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, -1, true, true, true, true));
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, 0, true, false, false, false));
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, 0, false, false, true, false));
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna4, 0, false, false, false, true));
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna3, -1, false, false, false, false));
		CHECK(!VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna3, 0, false, false, false, false));
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna3, 1, false, false, false, false));
		CHECK(VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna3, -1, true, false, false, false));
		CHECK(!VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna3, 1, false, true, false, false));
		CHECK(!VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Rdna2, -1, false, false, false, false));
		CHECK(!VulkanPolicy::ResolveD3D12NativeWmmaEnabled(A::Unknown, -1, false, false, false, false));
		// RDNA 4 candidates no longer need the opt-in flag (the caller gates via envOff): AmdDriverExt -> Sm610LinAlg
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x6Au, true, true, false, false) == NB::AmdDriverExt);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x6Au, true, true, true, false) == NB::None);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x6Au, true, true, false, false, true, false, true) == NB::AmdDriverExt);
		{
			const auto c = VulkanPolicy::OrderD3D12NativeWmmaBackends(A::Rdna4, true, true, 0x6Au, true, true, false, false, true, false, true);
			CHECK(c.count == 2u);
			CHECK(c.order[0] == NB::AmdDriverExt);
			CHECK(c.order[1] == NB::Sm610LinAlg);
		}
		// RDNA 4 with preferAmdExt=true opts in and flips priority to AmdDriverExt -> Sm610LinAlg
		{
			const auto c = VulkanPolicy::OrderD3D12NativeWmmaBackends(A::Rdna4, true, true, 0x6Au, true, true, false, false, true, true);
			CHECK(c.count == 2u);
			CHECK(c.order[0] == NB::AmdDriverExt);
			CHECK(c.order[1] == NB::Sm610LinAlg);
		}
		// RDNA 4 opted-in without Agility SDK 1.621 (SM 6.8) or with emulated LinAlg flags falls back cleanly to AmdDriverExt
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x68u, true, true, false, false, false, false, true) == NB::AmdDriverExt);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x6Au, true, true, false, false, false, false, true) == NB::AmdDriverExt);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x6Au, true, true, false, true) == NB::Sm610LinAlg);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, false, false, 0x6Au, true, true, false, false, true, false, true) == NB::Sm610LinAlg);
		// Non-WMMA pass bench: keys by (program, kind), sorts by time, keeps the heaviest grid and counts grid variants
		{
			using PK = VulkanPolicy::PassKind;
			VulkanPolicy::PassBenchWindow win;
			VulkanPolicy::PassBenchWindow::Report rep{};
			for (uint32_t b = 0; b < VulkanPolicy::PassBenchWindow::kReportBatches; ++b)
			{
				win.AddLaunch(0xAAAAull, PK::Dispatch, 0.30f, 160u, 90u, 1u);
				win.AddLaunch(0xAAAAull, PK::Dispatch, 0.10f, 80u, 45u, 1u);
				win.AddLaunch(0xBBBBull, PK::Dispatch, 0.05f, 40u, 23u, 1u);
				win.AddLaunch(0ull, PK::CopyTexture, 0.02f, 0u, 0u, 0u);
				win.AddLaunch(0xAAAAull, PK::WmmaFallback, 0.01f, 1u, 1u, 1u);
				rep = win.EndBatch(3u, 1u);
			}
			CHECK(rep.ready);
			CHECK(rep.batches == VulkanPolicy::PassBenchWindow::kReportBatches);
			CHECK(rep.genFrames == 3u);
			CHECK(rep.programs == 4u);
			CHECK(rep.entryCount == 4u);
			CHECK(rep.entries[0].key == 0xAAAAull && rep.entries[0].kind == PK::Dispatch);
			CHECK(std::fabs(rep.entries[0].msPerBatch - 0.40f) < 1e-3f);
			CHECK(std::fabs(rep.entries[0].launchesPerBatch - 2.0f) < 1e-4f);
			CHECK(rep.entries[0].gridX == 160u && rep.entries[0].gridY == 90u && rep.entries[0].gridVariants == 2u);
			CHECK(rep.entries[1].key == 0xBBBBull);
			CHECK(rep.entries[2].kind == PK::CopyTexture);
			CHECK(rep.entries[3].kind == PK::WmmaFallback);
			CHECK(std::fabs(rep.timedMsPerBatch - 0.48f) < 1e-3f);
			CHECK(std::fabs(rep.droppedPerBatch - 1.0f) < 1e-4f);
			CHECK(std::fabs(rep.otherMsPerBatch) < 1e-4f);
			CHECK(!win.EndBatch(3u, 0u).ready);
			CHECK(std::string(VulkanPolicy::PassKindName(PK::ClearUav)) == "clear_uav");
			CHECK(VulkanPolicy::ResolveNonWmmaPassBench(L"", true));
			CHECK(!VulkanPolicy::ResolveNonWmmaPassBench(L"", false));
			CHECK(VulkanPolicy::ResolveNonWmmaPassBench(L"1", false));
			CHECK(!VulkanPolicy::ResolveNonWmmaPassBench(L"0", true));
		}
		// v17r31: CoopLayerBenchWindow captures output UAV dims and dispatch grid per layer
		{
			VulkanPolicy::CoopLayerBenchWindow win;
			VulkanPolicy::CoopLayerBenchWindow::Report rep{};
			for (uint32_t b = 0; b < VulkanPolicy::CoopLayerBenchWindow::kReportBatches; ++b)
			{
				win.AddLaunch(14u, 0.020f, 160u, 90u, 8u, 10u, 12u, 7u);
				rep = win.EndBatch(2u, 0u);
			}
			CHECK(rep.ready);
			CHECK(rep.entryCount == 1u);
			CHECK(rep.entries[0].outW == 160u && rep.entries[0].outH == 90u && rep.entries[0].outSlices == 8u);
			CHECK(rep.entries[0].gridX == 10u && rep.entries[0].gridY == 12u && rep.entries[0].gridZ == 7u);
		}
		// v17r52: RDNA 3 is ON by default (AmdDriverExt via amd_ext_rdna3), never LinAlg unless forced; envOff disables it
		{
			const auto c0 = VulkanPolicy::OrderD3D12NativeWmmaBackends(A::Rdna3, true, true, 0x6Au, true, true, false, false, true, false);
			CHECK(c0.count == 1u);
			CHECK(c0.order[0] == NB::AmdDriverExt);
			const auto cOff = VulkanPolicy::OrderD3D12NativeWmmaBackends(A::Rdna3, true, true, 0x6Au, true, true, true, false, true, false);
			CHECK(cOff.count == 0u);
			const auto c = VulkanPolicy::OrderD3D12NativeWmmaBackends(A::Rdna3, true, true, 0x6Au, true, true, false, false, true, false, true);
			CHECK(c.count == 1u);
			CHECK(c.order[0] == NB::AmdDriverExt);
		}
		// v17r52: unified WMMA backend resolution (D3D12 native primary -> Vulkan bridge fallback; RDNA 2 dot4 under WMMA; XMX Port stock DXIL)
		{
			using WB = VulkanPolicy::WmmaD3D12Backend;
			// XMX Port (useWmmaModel = false) never activates WMMA native, Vulkan bridge, or dot4
			CHECK(VulkanPolicy::ResolveWmmaD3D12Backend(false, true, true, true) == WB::None);
			CHECK(!VulkanPolicy::WmmaBackendUsesCoopMatrix(WB::None));
			CHECK(!VulkanPolicy::ShouldUseWmmaVulkanBridge(false, false, false, true));
			// RDNA 3 & 4 primary: D3D12 Native WMMA wins even if bridgeAvailable is true (CoopMat = YES, bridge = false)
			CHECK(VulkanPolicy::ResolveWmmaD3D12Backend(true, true, true, true) == WB::NativeWmma);
			CHECK(VulkanPolicy::ResolveWmmaD3D12Backend(true, true, true, false) == WB::NativeWmma);
			CHECK(VulkanPolicy::WmmaBackendUsesCoopMatrix(WB::NativeWmma));
			CHECK(!VulkanPolicy::ShouldUseWmmaVulkanBridge(true, true, true, true));
			// RDNA 3 & 4 fallback: when D3D12 Native WMMA is unavailable/degraded, Vulkan bridge activates (CoopMat = YES, bridge = true)
			CHECK(VulkanPolicy::ResolveWmmaD3D12Backend(true, false, false, true) == WB::VulkanBridge);
			CHECK(VulkanPolicy::WmmaBackendUsesCoopMatrix(WB::VulkanBridge));
			CHECK(VulkanPolicy::ShouldUseWmmaVulkanBridge(true, false, false, true));
			// RDNA 2 & RDNA 3 iGPU under WMMA: D3D12 DP4a / dot4 (CoopMat = NO, bridge = false)
			CHECK(VulkanPolicy::ResolveWmmaD3D12Backend(true, false, true, false) == WB::Dot4);
			CHECK(!VulkanPolicy::WmmaBackendUsesCoopMatrix(WB::Dot4));
			CHECK(!VulkanPolicy::ShouldUseWmmaVulkanBridge(true, false, true, false));
			// Nothing available -> None
			CHECK(VulkanPolicy::ResolveWmmaD3D12Backend(true, false, false, false) == WB::None);
		}
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna3, true, false, 0x6Au, true, true, false, false) == NB::None);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna3, true, true, 0x6Au, true, true, false, true) == NB::Sm610LinAlg);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna3, false, false, 0x68u, true, true, false, false) == NB::None);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x6Au, false, true, false, true) == NB::None);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, true, true, 0x6Au, true, true, true, false) == NB::None);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna2, true, true, 0x6Au, true, true, false, false) == NB::None);
		CHECK(VulkanPolicy::IsNativeLinAlgWaveMmaFlags(0x1u));
		CHECK(!VulkanPolicy::IsNativeLinAlgWaveMmaFlags(0x0u));
		CHECK(!VulkanPolicy::IsNativeLinAlgWaveMmaFlags(0x3u)); // emulated inputs
		CHECK(!VulkanPolicy::IsNativeLinAlgWaveMmaFlags(0x5u)); // emulated outputs
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, false, false, 0x6Au, true, true, false, false, false) == NB::None);
		CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(A::Rdna4, false, false, 0x6Au, true, true, false, true, false) == NB::None);
		CHECK(VulkanPolicy::ShouldActivateVulkanBridgeOnNativeDegraded(A::Rdna4, false, false));
		CHECK(VulkanPolicy::ShouldActivateVulkanBridgeOnNativeDegraded(A::Rdna3, false, false));
		CHECK(!VulkanPolicy::ShouldActivateVulkanBridgeOnNativeDegraded(A::Rdna3, true, false));
		CHECK(VulkanPolicy::ShouldActivateVulkanBridgeOnNativeDegraded(A::Rdna3, true, true));
		CHECK(!VulkanPolicy::ShouldActivateVulkanBridgeOnNativeDegraded(A::Rdna2, false, false));

		// v17r79: Vendor-agnostic LinAlgCaps, emulated flag preservation, and AMD_LINALG_UNLOCK=1
		{
			using LS = VulkanPolicy::LinAlgSupportState;
			CHECK(VulkanPolicy::ResolveLinAlgQueryState(true, false) == LS::Yes);
			CHECK(VulkanPolicy::ResolveLinAlgQueryState(true, true) == LS::Yes);
			CHECK(VulkanPolicy::ResolveLinAlgQueryState(false, false) == LS::No);
			CHECK(VulkanPolicy::ResolveLinAlgQueryState(false, true) == LS::Unknown);
			CHECK(!VulkanPolicy::IsLinAlgOpEmulatedFlags(0x1u));
			CHECK(VulkanPolicy::IsLinAlgOpEmulatedFlags(0x3u));
			CHECK(VulkanPolicy::IsLinAlgOpEmulatedFlags(0x5u));

			// Non-AMD vendor (NVIDIA 0x10DE) never enters AMD unlock mode even if env is set;
			// 16x32x8 can be probed independently of 16x16x16 with emulated flag preserved.
			VulkanPolicy::LinAlgCaps nv{};
			nv.vendorId = 0x10DEu;
			nv.amdUnlockEnv = true;
			nv.sm610 = true;
			nv.linalgTier = VulkanPolicy::kLinearAlgebraTier10;
			nv.wave32 = true;
			nv.shape16x16x16.multiply = LS::No;
			nv.shape16x32x8.multiply = LS::Yes;
			nv.shape16x32x8.constructA = LS::Yes;
			nv.shape16x32x8.constructB = LS::Yes;
			nv.shape16x32x8.constructAcc = LS::Yes;
			nv.shape16x32x8.emulated = true;
			CHECK(!nv.IsUnlockMode());
			CHECK(nv.HasBasePrerequisites());
			CHECK(!nv.shape16x16x16.Usable());
			CHECK(nv.shape16x32x8.Usable());
			CHECK(nv.shape16x32x8.AllConfirmed());
			CHECK(!nv.shape16x32x8.NativeConfirmed());
			CHECK(nv.AnyWave32ShapeUsable());

			// v17r81: WMMA on NVIDIA RTX needs the 16x32x8 shape natively (all four answers yes, not emulated)
			{
				using VulkanPolicy::EvaluateNvidiaLinAlgK32;
				CHECK(std::strcmp(EvaluateNvidiaLinAlgK32(nv, false).reason, "shape_16x32x8_emulated") == 0);
				auto good = nv;
				good.shape16x32x8.emulated = false;
				CHECK(EvaluateNvidiaLinAlgK32(good, false).use);
				CHECK(std::strcmp(EvaluateNvidiaLinAlgK32(good, false).reason, "ok") == 0);
				CHECK(std::strcmp(EvaluateNvidiaLinAlgK32(good, true).reason, "environment_off") == 0);
				auto unknownB = good;
				unknownB.shape16x32x8.constructB = LS::Unknown;
				CHECK(std::strcmp(EvaluateNvidiaLinAlgK32(unknownB, false).reason, "shape_16x32x8_unsupported") == 0);
				auto noSm = good;
				noSm.sm610 = false;
				CHECK(std::strcmp(EvaluateNvidiaLinAlgK32(noSm, false).reason, "no_sm610") == 0);
				auto tier0 = good;
				tier0.linalgTier = 0u;
				CHECK(std::strcmp(EvaluateNvidiaLinAlgK32(tier0, false).reason, "linalg_tier") == 0);
				auto noW32 = good;
				noW32.wave32 = false;
				CHECK(std::strcmp(EvaluateNvidiaLinAlgK32(noW32, false).reason, "no_wave32") == 0);
				auto amd = good;
				amd.vendorId = 0x1002u;
				CHECK(!EvaluateNvidiaLinAlgK32(amd, false).use);
				CHECK(std::strcmp(VulkanPolicy::D3D12NativeWmmaBackendName(
					VulkanPolicy::D3D12NativeWmmaBackend::Sm610LinAlgK32), "sm610_linalg_k32") == 0);
			}

			// AMD (0x1002) with AMD_LINALG_UNLOCK=1 converts "no" -> Unknown and forces mandatory self-test.
			VulkanPolicy::LinAlgCaps amdUnlock{};
			amdUnlock.vendorId = 0x1002u;
			amdUnlock.amdUnlockEnv = true;
			amdUnlock.unlockMode = true;
			amdUnlock.sm610 = true;
			amdUnlock.linalgTier = VulkanPolicy::kLinearAlgebraTier10;
			amdUnlock.wave32 = true;
			amdUnlock.shape16x16x16.multiply = LS::Unknown;
			amdUnlock.shape16x16x16.constructA = LS::Unknown;
			amdUnlock.shape16x16x16.constructB = LS::Unknown;
			amdUnlock.shape16x16x16.constructAcc = LS::Unknown;
			CHECK(amdUnlock.IsUnlockMode());
			CHECK(amdUnlock.shape16x16x16.Usable());
			CHECK(!amdUnlock.shape16x16x16.AllConfirmed());
			CHECK(amdUnlock.RequiresMandatorySelfTest());

			const auto cRdna3Unlock = VulkanPolicy::OrderD3D12NativeWmmaBackends(
				A::Rdna3, true, true, 0x6Au, true, true, false, false, true, false, false, true);
			CHECK(cRdna3Unlock.count == 2u);
			CHECK(cRdna3Unlock.order[0] == NB::AmdDriverExt);
			CHECK(cRdna3Unlock.order[1] == NB::Sm610LinAlg);
			CHECK(VulkanPolicy::SelectD3D12NativeWmmaBackend(
				A::Rdna3, true, true, 0x6Au, true, true, false, true, true, false, false, true) == NB::Sm610LinAlg);
		}

		// v17r21: HwSpin geometric nap + ShutdownAdmission lock-free close/drain
		CHECK(HwSpin::CalcGeometricNapNs(0ull, HwSpin::kMaxMwaitxNapNs) == 0ull);
		CHECK(HwSpin::CalcGeometricNapNs(20'000ull, HwSpin::kMaxMwaitxNapNs) == 0ull);
		CHECK(HwSpin::CalcGeometricNapNs(60'000ull, HwSpin::kMaxMwaitxNapNs) == 30'000ull);
		CHECK(HwSpin::CalcGeometricNapNs(500'000ull, HwSpin::kMaxMwaitxNapNs) == HwSpin::kMaxMwaitxNapNs);
		CHECK(HwSpin::CalcGeometricNapNs(500'000ull, HwSpin::kMaxTpauseNapNs) == HwSpin::kMaxTpauseNapNs);
		{
			ShutdownAdmission adm;
			CHECK(adm.IsClosed());
			CHECK(adm.IsDrained());
			CHECK(!adm.TryEnter());
			CHECK(adm.Open());
			CHECK(!adm.IsClosed());
			CHECK(!adm.Open()); // cannot re-open while already open
			{
				ShutdownAdmission::Guard g1(adm);
				ShutdownAdmission::Guard g2(adm);
				CHECK(static_cast<bool>(g1));
				CHECK(static_cast<bool>(g2));
				CHECK(adm.ActiveCount() == 2u);
				adm.Close();
				CHECK(adm.IsClosed());
				CHECK(!adm.IsDrained());
				CHECK(!adm.TryEnter());
				CHECK(!adm.Open()); // cannot re-open until fully drained
			}
			CHECK(adm.IsDrained());
			CHECK(adm.ActiveCount() == 0u);
			CHECK(adm.WaitDrained(10u));
			CHECK(adm.Open()); // re-open allowed after full drain
		}

		// v17r15: Live A/B hotkey & target parsing
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"") == 0u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"0") == 0u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"off") == 0u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"F9") == 0x78u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"f1") == 0x70u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"F24") == 0x87u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"F25") == 0u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"Insert") == 0x2Du);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"a") == 0x41u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"0x78") == 0x78u);
		CHECK(VulkanPolicy::ParseVirtualKeyCode(L"120") == 120u);
		CHECK(VulkanPolicy::ParseAbToggleTarget(L"route") == VulkanPolicy::AbToggleTarget::Route);
		CHECK(VulkanPolicy::ParseAbToggleTarget(L"upskip") == VulkanPolicy::AbToggleTarget::UpSkipCache);
		CHECK(VulkanPolicy::ParseAbToggleTarget(L"flow_lds") == VulkanPolicy::AbToggleTarget::FlowLds);
	}

	// v17r9: Intel DIRECT bridge unconsumed-job watchdog (4 jobs before first execution, 8 jobs after)
	{
		CHECK(!VulkanPolicy::ShouldTripIntelDirectBridgeWatchdog(0u, 0u));
		CHECK(!VulkanPolicy::ShouldTripIntelDirectBridgeWatchdog(3u, 0u));
		CHECK(VulkanPolicy::ShouldTripIntelDirectBridgeWatchdog(4u, 0u));
		CHECK(!VulkanPolicy::ShouldTripIntelDirectBridgeWatchdog(4u, 1u));
		CHECK(!VulkanPolicy::ShouldTripIntelDirectBridgeWatchdog(7u, 10u));
		CHECK(VulkanPolicy::ShouldTripIntelDirectBridgeWatchdog(8u, 10u));
	}

	// v17r10: RDNA 3 dGPU Auto per-IN Flow LDS split & UpSkip 10x10 LDS cache A/B toggle
	{
		using F = VulkanPolicy::FlowLdsMode;
		CHECK(VulkanPolicy::ResolveEffectiveFlowLdsMode(F::Double, true, true) == F::SingleBoth);
		CHECK(VulkanPolicy::ResolveEffectiveFlowLdsMode(F::Double, true, false) == F::Double);
		CHECK(VulkanPolicy::ResolveEffectiveFlowLdsMode(F::Double, false, true) == F::Double);
		CHECK(VulkanPolicy::ResolveEffectiveFlowLdsMode(F::Double, false, false) == F::Double);
		CHECK(VulkanPolicy::ResolveEffectiveFlowLdsMode(F::SingleWin, true, true) == F::SingleWin);
		CHECK(VulkanPolicy::ResolveEffectiveFlowLdsMode(F::SingleWsm, true, false) == F::SingleWsm);
		CHECK(VulkanPolicy::ResolveEffectiveFlowLdsMode(F::SingleBoth, false, false) == F::SingleBoth);

		CHECK(!VulkanPolicy::GetUpSkipCacheEnabled());
		CHECK(VulkanPolicy::ParseUpSkipCacheEnv(L"1"));
		CHECK(VulkanPolicy::ParseUpSkipCacheEnv(L"true"));
		CHECK(VulkanPolicy::ParseUpSkipCacheEnv(L"on"));
		CHECK(!VulkanPolicy::ParseUpSkipCacheEnv(L"0"));
		CHECK(!VulkanPolicy::ParseUpSkipCacheEnv(L"off"));
		VulkanPolicy::SetUpSkipCacheEnabled(true);
		CHECK(VulkanPolicy::GetUpSkipCacheEnabled());
		VulkanPolicy::SetUpSkipCacheEnabled(false);
		CHECK(!VulkanPolicy::GetUpSkipCacheEnabled());
	}

	// v17r18: BenchRegressionMonitor (skip 60-batch warmup, 300-batch baseline, >20% trigger, gen_frames/context reset, rate limit)
	{
		VulkanPolicy::BenchRegressionMonitor mon{};
		// 1. First 60-batch window must be ignored even if slow (e.g. NTE 1.660 ms)
		CHECK(!mon.Observe(60u, 1u, 1.660).shouldLog);
		CHECK(mon.activeGenFrames == 0u);
		CHECK(mon.bestAvgMs == 0.0);

		// 2. First full 300-batch window sets baseline (NTE 1.421 ms)
		CHECK(!mon.Observe(300u, 1u, 1.421).shouldLog);
		CHECK(mon.activeGenFrames == 1u);
		CHECK(mon.bestAvgMs == 1.421);

		// 3. +15.9% slowdown (1.647 ms) stays below >20% threshold
		CHECK(!mon.Observe(300u, 1u, 1.647).shouldLog);

		// 4. +31.1% slowdown (1.863 ms) triggers regression snapshot once
		const auto d1 = mon.Observe(300u, 1u, 1.863);
		CHECK(d1.shouldLog);
		CHECK(d1.bestAvgMs == 1.421);
		CHECK(d1.ratio > 1.30 && d1.ratio < 1.32);

		// 5. Subsequent flat slow windows do not spam
		CHECK(!mon.Observe(300u, 1u, 1.866).shouldLog);
		CHECK(!mon.Observe(300u, 1u, 1.848).shouldLog);
		CHECK(!mon.Observe(300u, 1u, 2.000).shouldLog);

		// 6. Further >=15% worsening re-arms once (up to cap=2)
		const auto d2 = mon.Observe(300u, 1u, 2.200);
		CHECK(d2.shouldLog);
		CHECK(!mon.Observe(300u, 1u, 3.000).shouldLog); // cap=2 reached

		// 7. Live 2x -> 3x switch (gen_frames 1 -> 2) resets baseline with zero false trigger
		CHECK(!mon.Observe(300u, 2u, 2.097).shouldLog);
		CHECK(mon.activeGenFrames == 2u);
		CHECK(mon.bestAvgMs == 2.097);
		CHECK(mon.logsEmitted == 0u);
		CHECK(!mon.Observe(300u, 2u, 2.095).shouldLog);
		CHECK(mon.bestAvgMs == 2.095);

		// 8. Explicit Reset() (context/resolution/format recreation) clears all state
		mon.Reset();
		CHECK(mon.activeGenFrames == 0u);
		CHECK(mon.bestAvgMs == 0.0);
		CHECK(mon.logsEmitted == 0u);
		CHECK(!mon.Observe(60u, 2u, 2.620).shouldLog);
		CHECK(!mon.Observe(300u, 2u, 2.135).shouldLog);
		CHECK(mon.Observe(300u, 2u, 2.600).shouldLog);
	}

	{
		// v17r28: GPU-vendor & API UI feature visibility policy
		// NVIDIA D3D12: hides all Vulkan pacing, AMD Anti-Lag, AMD WMMA/tuning, and AMD FlipMeter; keeps DX12 DRED
		const auto nvDx12 = VulkanPolicy::ComputeUiFeatureVisibility(0x10DEu, true, false, true);
		CHECK(!nvDx12.showVulkanPacing);
		CHECK(!nvDx12.showVulkanAmdAntiLag);
		CHECK(nvDx12.showD3D12Diagnostics);
		CHECK(!nvDx12.showAmdWmmaD3D12);
		CHECK(!nvDx12.showAmdWmmaTuning);
		CHECK(!nvDx12.showAmdFlipMeter);

		// Intel Arc D3D12: hides all AMD WMMA/tuning, AMD Anti-Lag, Vulkan pacing, AMD FlipMeter; keeps DX12 DRED
		const auto intelDx12 = VulkanPolicy::ComputeUiFeatureVisibility(0x8086u, true, false, true);
		CHECK(!intelDx12.showVulkanPacing);
		CHECK(!intelDx12.showVulkanAmdAntiLag);
		CHECK(intelDx12.showD3D12Diagnostics);
		CHECK(!intelDx12.showAmdWmmaD3D12);
		CHECK(!intelDx12.showAmdWmmaTuning);
		CHECK(!intelDx12.showAmdFlipMeter);

		// AMD RDNA 3/4 D3D12 (WMMA supported): shows AMD D3D12 WMMA, tuning, FlipMeter, DRED; hides Vulkan pacing & Anti-Lag
		const auto amdDx12 = VulkanPolicy::ComputeUiFeatureVisibility(0x1002u, true, false, false);
		CHECK(!amdDx12.showVulkanPacing);
		CHECK(!amdDx12.showVulkanAmdAntiLag);
		CHECK(amdDx12.showD3D12Diagnostics);
		CHECK(amdDx12.showAmdWmmaD3D12);
		CHECK(amdDx12.showAmdWmmaTuning);
		CHECK(amdDx12.showAmdFlipMeter);

		// AMD RDNA 3/4 Vulkan (WMMA supported): shows Vulkan pacing, AMD Anti-Lag, WMMA tuning; hides DX12-only controls
		const auto amdVk = VulkanPolicy::ComputeUiFeatureVisibility(0x1002u, false, true, false);
		CHECK(amdVk.showVulkanPacing);
		CHECK(amdVk.showVulkanAmdAntiLag);
		CHECK(!amdVk.showD3D12Diagnostics);
		CHECK(!amdVk.showAmdWmmaD3D12);
		CHECK(amdVk.showAmdWmmaTuning);
		CHECK(!amdVk.showAmdFlipMeter);

		// AMD non-WMMA GPU (e.g. RDNA 1 / Vega, wmmaDisabled=true) on D3D12: hides WMMA controls
		const auto amdNoWmma = VulkanPolicy::ComputeUiFeatureVisibility(0x1002u, true, false, true);
		CHECK(!amdNoWmma.showAmdWmmaD3D12);
		CHECK(!amdNoWmma.showAmdWmmaTuning);

		// Unknown vendor before probe (vendorId=0, API unknown): keeps all controls visible
		const auto unk = VulkanPolicy::ComputeUiFeatureVisibility(0u, false, false, false);
		CHECK(unk.showVulkanPacing && unk.showVulkanAmdAntiLag && unk.showD3D12Diagnostics &&
		      unk.showAmdWmmaD3D12 && unk.showAmdWmmaTuning && unk.showAmdFlipMeter);

		// Wine/Proton + vkd3d-proton (D3D12 on Linux): hides Force DRED and Windows FlipMeter
		const auto wineDx12 = VulkanPolicy::ComputeUiFeatureVisibility(0x1002u, true, false, true, true);
		CHECK(!wineDx12.showD3D12Diagnostics);
		CHECK(!wineDx12.showAmdFlipMeter);
		CHECK(!wineDx12.showAmdWmmaD3D12);
	}

	{
		// v17r46: Model 16 Fusion U-Net chain policy (12 steps, 3 size classes, dimension & order validation)
		using namespace xefg_unet_chain;
		CHECK(kUNetSteps == 12u);
		CHECK(UNetSizeClass(960, 540) == 0);   // 1080p half-res (518,400 px <= 700,000)
		CHECK(UNetSizeClass(1280, 720) == 1);  // 1440p half-res (921,600 px <= 1,500,000)
		CHECK(UNetSizeClass(1920, 1080) == 2); // 4K half-res (2,073,600 px > 1,500,000)

		// Verify 1080p half-res (960x540) exact pyramid dimensions (including odd height 135 -> 68 -> 34)
		uint32_t outW[kUNetSteps]{}, outH[kUNetSteps]{};
		CHECK(ComputeUNetDims(960, 540, outW, outH));
		CHECK(outW[0] == 480 && outH[0] == 270);
		CHECK(outW[1] == 240 && outH[1] == 135);
		CHECK(outW[2] == 120 && outH[2] == 68);
		CHECK(outW[3] == 60  && outH[3] == 34);
		CHECK(outW[4] == 60  && outH[4] == 34);
		CHECK(outW[5] == 120 && outH[5] == 68);  // Up skip=2
		CHECK(outW[6] == 120 && outH[6] == 68);
		CHECK(outW[7] == 240 && outH[7] == 135); // Up skip=1
		CHECK(outW[8] == 240 && outH[8] == 135);
		CHECK(outW[9] == 480 && outH[9] == 270); // Up skip=0
		CHECK(outW[10] == 480 && outH[10] == 270);
		CHECK(outW[11] == 960 && outH[11] == 540); // Up skip=-1 (XeFG InTex)

		// Verify the three signed low-res Conv layers (LO=-128) match a3c3caa1, 06e97933, 9481d452
		CHECK(kUNetDefs[6].lo == -128 && kUNetDefs[8].lo == -128 && kUNetDefs[10].lo == -128);
		CHECK(kUNetDefs[0].lo == 0 && kUNetDefs[4].lo == 0 && kUNetDefs[11].lo == 0);
		CHECK(kUNetDefs[9].layerIdx == 9 && kUNetDefs[11].layerIdx == 9); // 3ed03daf appears twice

		// ValidateUNetChain accepts a valid 12-dispatch capture
		uint8_t idx[kUNetSteps]{};
		uint32_t cw[kUNetSteps]{}, ch[kUNetSteps]{};
		uint32_t curW = 960, curH = 540;
		for (uint32_t i = 0; i < kUNetSteps; ++i)
		{
			idx[i] = kUNetDefs[i].layerIdx;
			if (kUNetDefs[i].kind == UNetKind::Pool)
			{
				cw[i] = curW; ch[i] = curH;
				curW = (curW + 1u) / 2u; curH = (curH + 1u) / 2u;
			}
			else
			{
				cw[i] = outW[i]; ch[i] = outH[i];
				curW = outW[i]; curH = outH[i];
			}
		}
		uint32_t vW[kUNetSteps]{}, vH[kUNetSteps]{};
		CHECK(ValidateUNetChain(idx, cw, ch, vW, vH));
		CHECK(vW[11] == 960 && vH[11] == 540);

		// Rejects wrong layer order, wrong dimension, wrong length, or zero/oversize dims
		idx[5] = 11;
		CHECK(!ValidateUNetChain(idx, cw, ch, vW, vH));
		idx[5] = kUNetDefs[5].layerIdx;
		cw[3] = 999;
		CHECK(!ValidateUNetChain(idx, cw, ch, vW, vH));
		CHECK(!ComputeUNetDims(0, 540, outW, outH));
		CHECK(!ComputeUNetDims(9000, 540, outW, outH));
	}

	// When a generated frame is
	{
		CHECK(VulkanPolicy::TimeOfOutput(0u, 0u) == 0.5f);
		CHECK(VulkanPolicy::TimeOfOutput(0u, 1u) == 0.5f);
		CHECK(VulkanPolicy::TimeOfOutput(0u, 3u) == 0.25f);
		CHECK(VulkanPolicy::TimeOfOutput(1u, 3u) == 0.50f);
		CHECK(VulkanPolicy::TimeOfOutput(2u, 3u) == 0.75f);
		CHECK(VulkanPolicy::TimeOfOutput(9u, 3u) == 0.75f);
	}

	// Cleaner trails: 1 / distance by the depth, up to a factor, by the planes and by a projection of either hand and direction
	{
		using namespace CleanTrailsPolicy;
		CHECK(TileOf(360u) == 8u && TileOf(720u) == 8u && TileOf(1080u) == 16u && TileOf(1440u) == 24u && TileOf(2160u) == 32u);
		CHECK(WordsBytes(641u, 361u) == 81u * 46u * 32u);
		CHECK(BufferBytes(641u, 361u) == WordsBytes(641u, 361u) + 16u);
		CHECK(ShownParts(0) == 0u && ShownParts(1) == kColored && ShownParts(2) == kHalf && ShownParts(3) == 0u);
		const uint32_t none[2]{}, size[2]{ 960u, 540u };
		const float scale[2]{ 960.0f, -540.0f };
		const Side side = SideOf(none, size, none, scale, 1920u, 1080u);
		CHECK(side.vectorScale[0] == 1920.0f && side.vectorScale[1] == -1080.0f);
		constexpr float n = 0.1f, f = 1000.0f;
		for (const bool inverted : { false, true })
			for (const bool endless : { false, true })
				for (const float hand : { 1.0f, -1.0f })
				{
					// As DirectX has them: depth = [10] + [14] / distance, for the left hand
					const float a = endless ? (inverted ? 0.0f : 1.0f) : inverted ? -n / (f - n) : f / (f - n), b = endless ? (inverted ? n : -n) : inverted ? n * f / (f - n) : -n * f / (f - n);
					float projection[16]{};
					projection[10] = a * hand;
					projection[11] = hand;
					projection[14] = b;
					const float end = FarOf(projection, inverted);
					CHECK(endless ? end == 0.0f || end > 1e6f : std::abs(end - f / n) < 0.02f * f / n);
					CHECK(FarOf(projection, !inverted) == 0.0f); // the game says something else
					const Constants byPlanes = Make(1920u, 1080u, side, side, inverted, n, endless ? 0.0f : f, kWhole, 0.5f), byProjection = Make(1920u, 1080u, side, side, inverted, 1.0f, end, 0u, 0.5f);
					CHECK(byPlanes.tile == 16u && byPlanes.parts == kWhole && byProjection.parts == 0u);
					for (const Constants& c : { byPlanes, byProjection })
					{
						const auto away = [&](float distance) { return 1.0f / (c.nearness[0] + c.nearness[1] * (a + b / distance)); };
						CHECK(std::abs(away(20.0f) / away(10.0f) - 2.0f) < 0.02f);
						CHECK(std::abs(away(2.0f) / away(1.0f) - 2.0f) < 0.02f);
					}
				}
		const float nothing[16]{};
		CHECK(FarOf(nothing, true) == 0.0f && FarOf(nothing, false) == 0.0f);
	}

	// Idle-FG VRAM reclamation policy (360-frame dwell + recorded-frame deadlock guard)
	{
		uint32_t idle = 0u;
		for (uint32_t i = 0; i < VulkanPolicy::kIdleReclaimFrames - 1u; ++i)
		{
			idle = VulkanPolicy::NextIdleOffFrames(idle, false, false);
			CHECK(!VulkanPolicy::ShouldReclaimIdleOutputs(idle, true));
		}
		idle = VulkanPolicy::NextIdleOffFrames(idle, false, false);
		CHECK(idle == VulkanPolicy::kIdleReclaimFrames);
		CHECK(VulkanPolicy::ShouldReclaimIdleOutputs(idle, true));
		CHECK(!VulkanPolicy::ShouldReclaimIdleOutputs(idle, false));
		// Saturation prevents wraparound on long pauses
		CHECK(VulkanPolicy::NextIdleOffFrames(idle, false, false) == VulkanPolicy::kIdleReclaimFrames);
		// Recorded FG on this frame resets counter even if interpEnabled just turned off (#1158 deadlock guard)
		CHECK(VulkanPolicy::NextIdleOffFrames(idle, false, true) == 0u);
		// Re-enabling interpolation resets counter immediately
		CHECK(VulkanPolicy::NextIdleOffFrames(idle, true, false) == 0u);
	}

	// v17r48 U-Net chain runtime gate: RDNA 4 default-on, RDNA 3 opt-in (XEFG_NATIVE_CHAIN=1),
	// strict layout/arch match, native amd_driver_ext only (excludes RDNA 3 iGPU dot4), 256/256 self-test.
	{
		using namespace xefg_unet_chain;
		// RDNA 4: enabled on Default & ForceOn, disabled on ForceOff
		CHECK(ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna4, 256, UNetChainEnvMode::Default, true));
		CHECK(ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna4, 256, UNetChainEnvMode::ForceOn, true));
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna4, 256, UNetChainEnvMode::ForceOff, true));
		// RDNA 4 failure / mismatch guards
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, false, UNetArch::Rdna4, 256, UNetChainEnvMode::Default, true));  // bridge / dot4 blocked
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna3, 256, UNetChainEnvMode::Default, true));   // RDNA4 with rdna3 self-test/layout must stay OFF
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna3, 256, UNetChainEnvMode::ForceOn, true));   // layout mismatch blocked even with =1
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::None, 256, UNetChainEnvMode::Default, true));
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna4, 255, UNetChainEnvMode::Default, true));   // self-test must be 256/256
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna4, -1, UNetChainEnvMode::ForceOn, true));    // failed self-test blocked
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna4, true, UNetArch::Rdna4, 256, UNetChainEnvMode::Default, false));  // missing shaders blocked

		// v17r54: RDNA 3 enabled by default (RX 7800 XT verified EXACT + 1.03-1.23x), disabled on ForceOff (XEFG_NATIVE_CHAIN=0)
		CHECK(ShouldEnableUNetChain(UNetArch::Rdna3, true, UNetArch::Rdna3, 256, UNetChainEnvMode::Default, true));
		CHECK(ShouldEnableUNetChain(UNetArch::Rdna3, true, UNetArch::Rdna3, 256, UNetChainEnvMode::ForceOn, true));
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna3, true, UNetArch::Rdna3, 256, UNetChainEnvMode::ForceOff, true));
		// RDNA 3 iGPU (runs D3D12 dot4, isNativeAmdDriverExt == false) must stay OFF even with XEFG_NATIVE_CHAIN=1
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna3, false, UNetArch::Rdna3, 256, UNetChainEnvMode::ForceOn, true));
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna3, false, UNetArch::None, 256, UNetChainEnvMode::ForceOn, true));
		// RDNA 3 failure / mismatch guards
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna3, true, UNetArch::Rdna4, 256, UNetChainEnvMode::ForceOn, true));   // RDNA3 with rdna4 layout blocked
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna3, true, UNetArch::Rdna3, 255, UNetChainEnvMode::ForceOn, true));   // self-test must be 256/256
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna3, true, UNetArch::Rdna3, -1, UNetChainEnvMode::ForceOn, true));
		CHECK(!ShouldEnableUNetChain(UNetArch::Rdna3, true, UNetArch::Rdna3, 256, UNetChainEnvMode::ForceOn, false));

		// Non-RDNA3/4 (e.g. RDNA 2 / unknown) always OFF
		CHECK(!ShouldEnableUNetChain(UNetArch::None, true, UNetArch::None, 256, UNetChainEnvMode::ForceOn, true));
		CHECK(!ShouldEnableUNetChain(UNetArch::None, true, UNetArch::Rdna4, 256, UNetChainEnvMode::ForceOn, true));

		// The up passes: QUAD ones on RDNA 4 only, a setting decides for any GPU
		CHECK(UseQuadUps(UNetArch::Rdna4, -1) && !UseQuadUps(UNetArch::Rdna3, -1) && !UseQuadUps(UNetArch::None, -1));
		CHECK(!UseQuadUps(UNetArch::Rdna4, 0) && UseQuadUps(UNetArch::Rdna3, 1));
		// The second set of kernels, which waits less for memory: RDNA 4's layout has one, and it is used unless the setting says no
		CHECK(UseEarlyLoads(UNetArch::Rdna4, -1) && UseEarlyLoads(UNetArch::Rdna4, 1) && !UseEarlyLoads(UNetArch::Rdna4, 0));
		CHECK(!UseEarlyLoads(UNetArch::Rdna3, -1) && !UseEarlyLoads(UNetArch::Rdna3, 1) && !UseEarlyLoads(UNetArch::None, 1));
		// RDNA 3's small tiles: against its first set in the game, for each size by itself
		using Tiles = TileTrials;
		CHECK(SmallTilesMode(UNetArch::Rdna3, -1) == Tiles::Mode::Timed && SmallTilesMode(UNetArch::Rdna3, 1) == Tiles::Mode::Timed && SmallTilesMode(UNetArch::Rdna3, 0) == Tiles::Mode::Off &&
			SmallTilesMode(UNetArch::Rdna3, 2) == Tiles::Mode::Always && SmallTilesMode(UNetArch::Rdna4, 2) == Tiles::Mode::Off && SmallTilesMode(UNetArch::None, -1) == Tiles::Mode::Off);
		{
			Tiles tiles;
			tiles.Reset(Tiles::Mode::Off);
			CHECK(!tiles.Next(960u, 540u, true).inSmall);
			tiles.Reset(Tiles::Mode::Always);
			CHECK(tiles.Next(960u, 540u, true).inSmall && tiles.Next(960u, 540u, true).tag == 0u && tiles.Next(960u, 540u, false).inSmall);

			// Small tiles are faster at one size and slower at the other, which take turns. The times come three pictures late
			tiles.Reset(Tiles::Mode::Timed);
			struct Late { uint32_t tag; double seconds; };
			std::vector<Late> late;
			int settled = 0;
			bool answers[2]{};
			for (int i = 0; i < 4000; ++i)
			{
				const bool whole = i % 2 == 0;
				const auto turn = whole ? tiles.Next(1280u, 720u, true) : tiles.Next(640u, 360u, true);
				const double noise = 1.0 + 0.004 * ((i * 7919) % 11 - 5) / 5.0;
				late.push_back({ turn.tag, (whole ? turn.inSmall ? 0.9e-3 : 1.0e-3 : turn.inSmall ? 0.33e-3 : 0.3e-3) * noise });
				if (late.size() > 3u)
				{
					if (tiles.Took(late.front().tag, late.front().seconds))
					{
						const auto is = tiles.Settled();
						++settled;
						answers[is.width == 1280u ? 0 : 1] = is.inSmall;
						CHECK(is.times && (is.width == 1280u ? is.height == 720u && std::abs(is.gain - 0.1) < 0.01 : is.width == 640u && is.height == 360u && is.gain < 0.0));
					}
					late.erase(late.begin());
				}
			}
			CHECK(settled == 2 && answers[0] && !answers[1]);
			CHECK(tiles.Next(1280u, 720u, true).inSmall && tiles.Next(1280u, 720u, true).tag == 0u && !tiles.Next(640u, 360u, true).inSmall && tiles.Next(1280u, 720u, false).inSmall);

			// A card without times: the first set
			tiles.Reset(Tiles::Mode::Timed);
			for (int i = 0; i < 2000; ++i)
				tiles.Took(tiles.Next(1920u, 1080u, true).tag, 0.0);
			CHECK(!tiles.Next(1920u, 1080u, true).inSmall && !tiles.Settled().times);
			// A picture with other work isn't timed, and neither is one whose time was given up
			tiles.Reset(Tiles::Mode::Timed);
			CHECK(tiles.Next(1920u, 1080u, false).tag == 0u && !tiles.Took(0u, 1.0) && !tiles.Took(77u, 1.0));
		}
		CHECK(UpPassGroups(960u, 540u, false) == 8100u && UpPassGroups(960u, 540u, true) == 2025u);
		CHECK(UpPassGroups(121u, 69u, false) == 131u && UpPassGroups(121u, 69u, true) == 34u); // 61 x 35 threads
		CHECK(UpPassGroups(1u, 1u, true) == 1u);

		// Weight-table churn guard (<= 3 repacks allowed; > 3 disables chain)
		CHECK(!IsWeightRepackExcessive(0u));
		CHECK(!IsWeightRepackExcessive(1u));
		CHECK(!IsWeightRepackExcessive(kMaxRepacksPerContext));
		CHECK(IsWeightRepackExcessive(kMaxRepacksPerContext + 1u));

		// Weight repack key (context, model): rotating descriptor pointer on same (context, model) never repacks.
		constexpr UNetWeightKey kCtx1M16{ 0x1000u, 16 };
		constexpr UNetWeightKey kCtx1M18{ 0x1000u, 18 };
		constexpr UNetWeightKey kCtx2M16{ 0x2000u, 16 };
		CHECK(ShouldRepackUNetWeights(false, {}, kCtx1M16));
		CHECK(!ShouldRepackUNetWeights(true, kCtx1M16, kCtx1M16));
		CHECK(ShouldRepackUNetWeights(true, kCtx1M16, kCtx1M18));
		CHECK(ShouldRepackUNetWeights(true, kCtx1M16, kCtx2M16));
	}

	// v17r49 RealVendor policy: expose AMD VendorId (0x1002) to XeFG ONLY for DP4a model 18
	// when the real GPU is AMD, DXGI reports a spoofed non-AMD vendor, and env override is not off. A spoofed Intel GPU always.
	{
		using namespace RealVendorPolicy;
		constexpr int32_t kModel16 = 16;
		constexpr int32_t kModel17 = 17;
		constexpr int32_t kModel18 = kDp4aModel;
		constexpr uint32_t kAmd = 0x1002u;
		constexpr uint32_t kNvidia = 0x10DEu;
		constexpr uint32_t kIntel = 0x8086u;

		// Model 18 + real AMD + spoofed DXGI (NVIDIA or Intel) + env enabled => true
		CHECK(ShouldShowRealVendorToXeFG(kModel18, kAmd, kNvidia, false));
		CHECK(ShouldShowRealVendorToXeFG(kModel18, kAmd, kIntel, false));
		// Env disabled (XEFG_REAL_VENDOR=0 / DLSSG_TO_XEFG_REAL_VENDOR=0) => false
		CHECK(!ShouldShowRealVendorToXeFG(kModel18, kAmd, kNvidia, true));
		// Unspoofed AMD (DXGI already reports 0x1002) => false (zero-risk no-op)
		CHECK(!ShouldShowRealVendorToXeFG(kModel18, kAmd, kAmd, false));
		// Model 16 (XMX Port / WMMA) NEVER enables RealVendor, even on spoofed AMD
		CHECK(!ShouldShowRealVendorToXeFG(kModel16, kAmd, kNvidia, false));
		CHECK(!ShouldShowRealVendorToXeFG(kModel16, kAmd, kIntel, false));
		CHECK(!ShouldShowRealVendorToXeFG(kModel16, kAmd, kAmd, false));
		CHECK(!ShouldShowRealVendorToXeFG(kModel16, kAmd, kNvidia, true));
		// Model 17 (Intel native XMX) / unknown model => false
		CHECK(!ShouldShowRealVendorToXeFG(kModel17, kAmd, kNvidia, false));
		CHECK(!ShouldShowRealVendorToXeFG(0, kAmd, kNvidia, false));
		// Real Intel, spoofed => true for every model and for XeFG's own pick (0); unspoofed or turned off => false
		for (int32_t model : { 0, kModel16, kModel17, kModel18 })
		{
			CHECK(ShouldShowRealVendorToXeFG(model, kIntel, kNvidia, false));
			CHECK(!ShouldShowRealVendorToXeFG(model, kIntel, kIntel, false));
			CHECK(!ShouldShowRealVendorToXeFG(model, kIntel, kNvidia, true));
		}
		// Other real GPUs (NVIDIA, unknown) => always false (spoofed or not)
		for (int32_t model : { kModel16, kModel18 })
		{
			for (uint32_t realVen : { kNvidia, 0u })
			{
				for (uint32_t dxgiVen : { kAmd, kNvidia, kIntel, 0u })
				{
					for (bool envOff : { false, true })
					{
						CHECK(!ShouldShowRealVendorToXeFG(model, realVen, dxgiVen, envOff));
					}
				}
			}
		}
	}

	// v17r50 U-Net chain async compile + non-blocking self-test state machine & readback evaluation.
	{
		using namespace xefg_unet_chain;
		constexpr int32_t kSentinel = static_cast<int32_t>(kSelfTestSentinel);
		// Sentinel must lie outside reachable self-test output range (|sum| <= 5000 + 16*128*128 = 267144)
		CHECK(kSentinel < -267144 || kSentinel > 267144);

		// EvaluateSelfTestReadback: null / empty -> Fail; any sentinel -> Pending; all match -> Pass; mismatch -> Fail
		int32_t expected[256]{};
		int32_t got[256]{};
		for (int i = 0; i < 256; ++i)
		{
			expected[i] = (i * 37) - 4000;
			got[i] = kSentinel;
		}
		CHECK(EvaluateSelfTestReadback(nullptr, expected, 256) == SelfTestOutcome::Fail);
		CHECK(EvaluateSelfTestReadback(got, nullptr, 256) == SelfTestOutcome::Fail);
		CHECK(EvaluateSelfTestReadback(got, expected, 0) == SelfTestOutcome::Fail);
		// All sentinel -> Pending
		CHECK(EvaluateSelfTestReadback(got, expected, 256) == SelfTestOutcome::Pending);
		// Partial write (first 255 written, even with a mismatch at 0, last still sentinel) -> Pending
		for (int i = 0; i < 255; ++i) got[i] = expected[i];
		got[0] = expected[0] + 1;
		CHECK(EvaluateSelfTestReadback(got, expected, 256) == SelfTestOutcome::Pending);
		// All 256 written, 1 mismatch -> Fail
		got[255] = expected[255];
		CHECK(EvaluateSelfTestReadback(got, expected, 256) == SelfTestOutcome::Fail);
		// All 256 exact match -> Pass
		got[0] = expected[0];
		CHECK(EvaluateSelfTestReadback(got, expected, 256) == SelfTestOutcome::Pass);

		// Generation check (stale background compile job after Disable/Reset/re-Install must be rejected)
		CHECK(!IsChainGenerationCurrent(0u, 0u));
		CHECK(!IsChainGenerationCurrent(0u, 1u));
		CHECK(IsChainGenerationCurrent(1u, 1u));
		CHECK(!IsChainGenerationCurrent(1u, 2u));
		CHECK(IsChainGenerationCurrent(5u, 5u));

		// ShouldRecordSelfTest: only once when Compiling/SelfTestPending, PSO ready, not yet recorded, Pending
		CHECK(ShouldRecordSelfTest(ChainInstallState::Compiling, true, false, SelfTestOutcome::Pending));
		CHECK(ShouldRecordSelfTest(ChainInstallState::SelfTestPending, true, false, SelfTestOutcome::Pending));
		CHECK(!ShouldRecordSelfTest(ChainInstallState::Compiling, false, false, SelfTestOutcome::Pending));
		CHECK(!ShouldRecordSelfTest(ChainInstallState::Compiling, true, true, SelfTestOutcome::Pending));
		CHECK(!ShouldRecordSelfTest(ChainInstallState::Compiling, true, false, SelfTestOutcome::Pass));
		CHECK(!ShouldRecordSelfTest(ChainInstallState::Ready, true, false, SelfTestOutcome::Pending));
		CHECK(!ShouldRecordSelfTest(ChainInstallState::Unavailable, true, false, SelfTestOutcome::Pending));
		CHECK(!ShouldRecordSelfTest(ChainInstallState::Idle, true, false, SelfTestOutcome::Pending));

		// RDNA 4 (Default): self-test finishes before kernels -> stays Compiling -> hits total -> Ready
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 10, 35, SelfTestOutcome::Pending,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Compiling);
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 10, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Compiling);
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Ready);

		// RDNA 4 (Default): kernels finish before self-test -> SelfTestPending -> Pass -> Ready
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 35, 35, SelfTestOutcome::Pending,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::SelfTestPending);
		CHECK(NextChainInstallState(ChainInstallState::SelfTestPending, 35, 35, SelfTestOutcome::Pending,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::SelfTestPending);
		CHECK(NextChainInstallState(ChainInstallState::SelfTestPending, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Ready);

		// Self-test failure or 120-frame timeout or compile failure -> Unavailable
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 10, 35, SelfTestOutcome::Fail,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Unavailable);
		CHECK(NextChainInstallState(ChainInstallState::SelfTestPending, 35, 35, SelfTestOutcome::Fail,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Unavailable);
		CHECK(NextChainInstallState(ChainInstallState::SelfTestPending, 35, 35, SelfTestOutcome::Pending,
		    UNetChainEnvMode::Default, UNetArch::Rdna4, /*selfTestTimedOut=*/true) == ChainInstallState::Unavailable);
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 10, 35, SelfTestOutcome::Pending,
		    UNetChainEnvMode::Default, UNetArch::Rdna4, /*selfTestTimedOut=*/false, /*compileFailed=*/true) == ChainInstallState::Unavailable);

		// RDNA 3 (Default, v17r54: on by default): kernels + self-test Pass -> Ready, like RDNA 4
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 35, 35, SelfTestOutcome::Pending,
		    UNetChainEnvMode::Default, UNetArch::Rdna3) == ChainInstallState::SelfTestPending);
		CHECK(NextChainInstallState(ChainInstallState::SelfTestPending, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::Default, UNetArch::Rdna3) == ChainInstallState::Ready);
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::Default, UNetArch::Rdna3) == ChainInstallState::Ready);

		// RDNA 3 (ForceOn / XEFG_NATIVE_CHAIN=1): reaches Ready once kernels + self-test Pass
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::ForceOn, UNetArch::Rdna3) == ChainInstallState::Ready);
		CHECK(NextChainInstallState(ChainInstallState::SelfTestPending, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::ForceOn, UNetArch::Rdna3) == ChainInstallState::Ready);

		// ForceOff or UNetArch::None always Unavailable; terminal states stay put
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::ForceOff, UNetArch::Rdna4) == ChainInstallState::Unavailable);
		CHECK(NextChainInstallState(ChainInstallState::Compiling, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::ForceOn, UNetArch::None) == ChainInstallState::Unavailable);
		CHECK(NextChainInstallState(ChainInstallState::Idle, 0, 0, SelfTestOutcome::Pending,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Idle);
		CHECK(NextChainInstallState(ChainInstallState::Ready, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Ready);
		CHECK(NextChainInstallState(ChainInstallState::Unavailable, 35, 35, SelfTestOutcome::Pass,
		    UNetChainEnvMode::Default, UNetArch::Rdna4) == ChainInstallState::Unavailable);
	}

	// v17r51 Dispatch graph dump policy: tick->us, FNV-1a tagging, group totals, producer->consumer edges, TSV format.
	{
		using namespace xefg_dispatch_dump;

		// ClassifyLayerGroup: 1..11 = U-Net, 12..17 = Flow, 0 / >17 = Stock
		CHECK(ClassifyLayerGroup(0) == DispatchGroup::Stock);
		CHECK(ClassifyLayerGroup(1) == DispatchGroup::Unet);
		CHECK(ClassifyLayerGroup(11) == DispatchGroup::Unet);
		CHECK(ClassifyLayerGroup(12) == DispatchGroup::Flow);
		CHECK(ClassifyLayerGroup(17) == DispatchGroup::Flow);
		CHECK(ClassifyLayerGroup(18) == DispatchGroup::Stock);

		// FNV-1a 64-bit deterministic hash & stock PSO tag formatting
		const char sampleA[] = "DXBC_FLOW_TEST_A";
		const char sampleB[] = "DXBC_FLOW_TEST_B";
		const uint64_t hA = Fnv1a64(sampleA, sizeof(sampleA) - 1);
		const uint64_t hB = Fnv1a64(sampleB, sizeof(sampleB) - 1);
		CHECK(hA != hB);
		CHECK(hA == Fnv1a64(sampleA, sizeof(sampleA) - 1));
		const std::string tagA = FormatStockPsoTag(15948u, hA);
		CHECK(tagA.rfind("stock:15948:", 0) == 0);
		CHECK(tagA.size() == std::string("stock:15948:").size() + 16u);

		// TicksToMicros & AreTimestampsReady sentinel handling
		CHECK(std::fabs(TicksToMicros(1000ull, 1100ull, 100000000ull) - 1.0) < 1e-9);
		CHECK(std::fabs(TicksToMicros(500ull, 200ull, 100000000ull) - 0.0) < 1e-9);
		CHECK(std::fabs(TicksToMicros(100ull, 200ull, 0ull) - 0.0) < 1e-9);
		const uint64_t pendingTicks[4] = { 10ull, 20ull, 30ull, kTimestampSentinel };
		const uint64_t readyTicks[4] = { 10ull, 20ull, 30ull, 40ull };
		CHECK(!AreTimestampsReady(nullptr, 4));
		CHECK(!AreTimestampsReady(readyTicks, 0));
		CHECK(!AreTimestampsReady(pendingTicks, 4));
		CHECK(AreTimestampsReady(readyTicks, 4));

		// ComputeGroupTotals + BuildProducerConsumerEdges + FormatDispatchGraphTsv
		std::vector<DispatchRecord> recs;
		// 0: flow layer 12 (fc1b8a04) writes res 0x1000, reads input 0x900
		{
			DispatchRecord r{};
			r.index = 0; r.layer1Based = 12; r.group = ClassifyLayerGroup(12); r.mode = DispatchMode::Native;
			r.name = "fc1b8a04"; r.gx = 80; r.gy = 90; r.gz = 7; r.barriersBefore = 2;
			r.rootConsts = { 640u, 360u };
			r.resources.push_back({ 0, 0, ResourceAccess::Srv, 0x900u, "input_feat", 640, 360, 28 });
			r.resources.push_back({ 0, 1, ResourceAccess::Uav, 0x1000u, "flow_mid", 640, 360, 10 });
			r.startTick = 1000ull; r.endTick = 11000ull; // 100 us at 100 MHz
			recs.push_back(std::move(r));
		}
		// 1: stock XeFG dispatch reads 0x1000, writes 0x2000
		{
			DispatchRecord r{};
			r.index = 1; r.layer1Based = 0; r.group = ClassifyLayerGroup(0); r.mode = DispatchMode::Stock;
			r.name = "stock:4096:0123456789abcdef"; r.gx = 40; r.gy = 45; r.gz = 1; r.barriersBefore = 1;
			r.resources.push_back({ 0, 0, ResourceAccess::Srv, 0x1000u, "flow_mid", 640, 360, 10 });
			r.resources.push_back({ 0, 1, ResourceAccess::Uav, 0x2000u, "stock_out", 640, 360, 10 });
			r.startTick = 12000ull; r.endTick = 17000ull; // 50 us at 100 MHz
			recs.push_back(std::move(r));
		}
		// 2: U-Net chain step 11 reads 0x2000, writes 0x3000
		{
			DispatchRecord r{};
			r.index = 2; r.layer1Based = 9; r.group = ClassifyLayerGroup(9); r.mode = DispatchMode::Chain;
			r.name = "3ed03daf"; r.gx = 80; r.gy = 45; r.gz = 1; r.barriersBefore = 1;
			r.resources.push_back({ 0, 0, ResourceAccess::Srv, 0x2000u, "stock_out", 640, 360, 10 });
			r.resources.push_back({ 0, 1, ResourceAccess::Uav, 0x3000u, "unet_out", 1280, 720, 10 });
			r.startTick = 18000ull; r.endTick = 43000ull; // 250 us at 100 MHz
			recs.push_back(std::move(r));
		}

		const auto totals = ComputeGroupTotals(recs, 100000000ull);
		CHECK(totals.totalCount == 3u && totals.unetCount == 1u && totals.flowCount == 1u && totals.stockCount == 1u);
		CHECK(std::fabs(totals.totalUs - 400.0) < 1e-6);
		CHECK(std::fabs(totals.flowUs - 100.0) < 1e-6);
		CHECK(std::fabs(totals.stockUs - 50.0) < 1e-6);
		CHECK(std::fabs(totals.unetUs - 250.0) < 1e-6);

		const auto edges = BuildProducerConsumerEdges(recs);
		CHECK(edges.size() == 4u);
		// 0x900: external input (reader 0 only -> not intermediate)
		CHECK(edges[0].resourcePtr == 0x900u && !edges[0].IsIntermediate() && edges[0].writers.empty() && edges[0].readers.size() == 1u);
		// 0x1000: intermediate (writer 0 -> reader 1)
		CHECK(edges[1].resourcePtr == 0x1000u && edges[1].IsIntermediate() && edges[1].writers.size() == 1u && edges[1].writers[0] == 0u && edges[1].readers.size() == 1u && edges[1].readers[0] == 1u);
		// 0x2000: intermediate (writer 1 -> reader 2)
		CHECK(edges[2].resourcePtr == 0x2000u && edges[2].IsIntermediate() && edges[2].writers[0] == 1u && edges[2].readers[0] == 2u);
		// 0x3000: output (writer 2 only -> not intermediate)
		CHECK(edges[3].resourcePtr == 0x3000u && !edges[3].IsIntermediate() && edges[3].writers.size() == 1u && edges[3].readers.empty());

		const std::string tsv = FormatDispatchGraphTsv(recs, 100000000ull, "test_header");
		CHECK(tsv.find("# test_header") != std::string::npos);
		CHECK(tsv.find("ticks	us	p90_us	root_consts") != std::string::npos);
		CHECK(tsv.find("fc1b8a04	flow	native") != std::string::npos);
		CHECK(tsv.find("# SUMMARY") != std::string::npos);
		CHECK(tsv.find("# PRODUCER_CONSUMER_EDGES") != std::string::npos);
		CHECK(tsv.find("0x1000	flow_mid	640	360	10	yes	0	1") != std::string::npos);

		CHECK(tsv.find("\tframe_index\tframe_count\n") != std::string::npos);

		// v17r58b: multi-frame consecutive dump trigger (starts strictly on frameIndex==1) & filename formatting
		CHECK(!ShouldStartMultiDump(120u, 121u, 1u, 0u, 3u));
		CHECK(!ShouldStartMultiDump(121u, 121u, 2u, 0u, 3u));
		CHECK(!ShouldStartMultiDump(122u, 121u, 3u, 0u, 3u));
		CHECK(ShouldStartMultiDump(123u, 121u, 1u, 0u, 3u));
		CHECK(ShouldStartMultiDump(124u, 121u, 2u, 1u, 3u));
		CHECK(ShouldStartMultiDump(125u, 121u, 3u, 2u, 3u));
		CHECK(!ShouldStartMultiDump(126u, 121u, 1u, 3u, 3u));
		CHECK(ShouldStartMultiDump(121u, 121u, 0u, 0u, 1u));
		CHECK(FormatDumpFilename(2560u, 1440u, 16, "rdna3", 0u, 0u, 0u, 1u) == "dispatch_graph_2560x1440_m16_rdna3.tsv");
		CHECK(FormatDumpFilename(2560u, 1440u, 16, "rdna3", 1u, 3u, 0u, 3u) == "dispatch_graph_2560x1440_m16_rdna3_f3_i1_s0.tsv");
		CHECK(FormatDumpFilename(2560u, 1440u, 16, "rdna3", 2u, 3u, 1u, 3u) == "dispatch_graph_2560x1440_m16_rdna3_f3_i2_s1.tsv");

		// v17r54: ComputePercentileUs (p50 median + p90)
		CHECK(ComputePercentileUs({}, 0.5) == 0.0);
		CHECK(ComputePercentileUs({ 42.0 }, 0.9) == 42.0);
		{
			const double p50 = ComputePercentileUs({ 50.0, 10.0, 30.0, 20.0, 40.0 }, 0.5);
			const double p90 = ComputePercentileUs({ 50.0, 10.0, 30.0, 20.0, 40.0 }, 0.9);
			CHECK(p50 > 29.99 && p50 < 30.01);
			CHECK(p90 > 45.99 && p90 < 46.01);
		}
	}

	// v17r54: VariantSelectionPolicy (empty production table preserves behavior; sample table & ResClass)
	{
		using namespace xefg_wmma_variant;
		using A = VulkanPolicy::AmdArch;
		CHECK(ClassifyResolution(1920u, 1080u) == ResClass::Le1080p);
		CHECK(ClassifyResolution(1280u, 720u) == ResClass::Le1080p);
		CHECK(ClassifyResolution(2560u, 1440u) == ResClass::Le1440p);
		CHECK(ClassifyResolution(3840u, 2160u) == ResClass::Gt1440p);

		CHECK(!ShouldAdoptOverrideVariant(false, 1.50));
		CHECK(!ShouldAdoptOverrideVariant(true, 1.029));
		CHECK(ShouldAdoptOverrideVariant(true, 1.03));
		CHECK(ShouldAdoptOverrideVariant(true, 1.15));

		// Empty production table -> always LayerVariant::Default
		CHECK(SelectVariant(A::Rdna4, "aa016078", ResClass::Le1440p) == LayerVariant::Default);
		CHECK(SelectVariant(A::Rdna3, "3452733", ResClass::Gt1440p) == LayerVariant::Default);
		CHECK(SelectVariant(A::Rdna2, "fc1b8a04", ResClass::Le1080p) == LayerVariant::Default);

		// Sample table lookup
		constexpr VariantOverrideEntry kSample[] = {
			{ A::Rdna3, "748b0baf", ResClass::Le1080p, LayerVariant::Dot4Wave64 },
			{ A::Rdna4, "3452733",  ResClass::Gt1440p, LayerVariant::LinAlg },
		};
		CHECK(SelectVariantFromTable(kSample, 2u, A::Rdna3, "748b0baf", ResClass::Le1080p) == LayerVariant::Dot4Wave64);
		CHECK(SelectVariantFromTable(kSample, 2u, A::Rdna3, "748b0baf", ResClass::Le1440p) == LayerVariant::Default);
		CHECK(SelectVariantFromTable(kSample, 2u, A::Rdna4, "3452733",  ResClass::Gt1440p) == LayerVariant::LinAlg);
		CHECK(SelectVariantFromTable(kSample, 2u, A::Rdna4, "aa016078", ResClass::Gt1440p) == LayerVariant::Default);
	}

	// v17r55: LayerBenchPolicy (--shapes graph_*.tsv parsing -> gx*intelW, gy*intelH, gz + layer_bench TSV)
	{
		using namespace xefg_layer_bench;
		const std::string sampleGraph =
			"# v17r54 XeFgGraphProbe 2560x1440 f1 frame_idx=0 model=16 arch=rdna3\n"
			"# timestamp_freq_hz=100000000	dispatches=3\n"
			"idx	name	group	mode	gx	gy	gz	barriers_before	ticks	us	p90_us	root_consts	srv	uav\n"
			"0	aa016078	unet	stock	80	45	1	1	1000	10.000	11.000	-	-	-\n"
			"1	3ed03daf	unet	stock	160	45	1	1	2000	20.000	21.000	-	-	-\n"
			"2	3452733	flow	stock	80	45	28	1	3000	30.000	32.000	-	-	-\n"
			"3	stock:1234:abcdef	stock	stock	10	10	1	0	500	5.000	5.500	-	-	-\n"
			"\n# SUMMARY\n";
		const auto parsed = ParseGraphTsvShapes(sampleGraph);
		CHECK(parsed.resLabel == "2560x1440");
		CHECK(parsed.byProgram.size() == 3u);
		// aa016078: intelW=16, intelH=16 -> 80*16=1280, 45*16=720
		CHECK(parsed.byProgram.at("aa016078").outW == 1280u && parsed.byProgram.at("aa016078").outH == 720u && parsed.byProgram.at("aa016078").outZ == 1u);
		// 3ed03daf: intelW=16, intelH=32 -> 160*16=2560, 45*32=1440
		CHECK(parsed.byProgram.at("3ed03daf").outW == 2560u && parsed.byProgram.at("3ed03daf").outH == 1440u);
		// 3452733: intelW=8, intelH=8 -> 80*8=640, 45*8=360, z=28
		CHECK(parsed.byProgram.at("3452733").outW == 640u && parsed.byProgram.at("3452733").outH == 360u && parsed.byProgram.at("3452733").outZ == 28u);

		const std::string btsv = FormatLayerBenchTsv({
			{ "aa016078", "2560x1440", "dot4", 330.5, 340.0, 0.5200, true },
			{ "aa016078", "2560x1440", "dot4_w64", 210.0, 215.0, 0.8185, true },
			{ "aa016078", "2560x1440", "amd_ext_rdna3", 171.9, 175.0, 1.0000, true },
		}, "test_bench");
		CHECK(btsv.find("layer	res	variant	p50_us	p90_us	ratio_vs_default	exact") != std::string::npos);
		CHECK(btsv.find("aa016078	2560x1440	dot4_w64	210.000	215.000	0.8185	EXACT") != std::string::npos);
	}

	{
		// v17r58h: ValidateUNetChainDetailed failure diagnosis + UNetChainDiagTracker dedup/counters/300-exec summary.
		using namespace xefg_unet_chain;
		std::array<uint8_t, kUNetSteps> layers{};
		std::array<uint32_t, kUNetSteps> cw{};
		std::array<uint32_t, kUNetSteps> ch{};
		uint32_t outW[kUNetSteps]{};
		uint32_t outH[kUNetSteps]{};

		// Build valid 2560x1440 chain dimensions.
		uint32_t expectedOutW[kUNetSteps]{};
		uint32_t expectedOutH[kUNetSteps]{};
		CHECK(ComputeUNetDims(2560u, 1440u, expectedOutW, expectedOutH));
		for (uint32_t i = 0; i < kUNetSteps; ++i)
		{
			layers[i] = kUNetDefs[i].layerIdx;
			if (kUNetDefs[i].kind == UNetKind::Pool)
			{
				cw[i] = (i == 0u) ? 2560u : expectedOutW[i - 1u];
				ch[i] = (i == 0u) ? 1440u : expectedOutH[i - 1u];
			}
			else
			{
				cw[i] = expectedOutW[i];
				ch[i] = expectedOutH[i];
			}
		}
		const auto okRes = ValidateUNetChainDetailed(layers, cw, ch, outW, outH);
		CHECK(okRes.ok);
		CHECK(okRes.reason == UNetValidateReason::Ok);
		CHECK(std::string_view(UNetValidateReasonName(okRes.reason)) == "ok");

		// BadSize
		const auto badSize = ValidateUNetChainDetailed(std::span<const uint8_t>(layers.data(), kUNetSteps - 1u), cw, ch, outW, outH);
		CHECK(!badSize.ok);
		CHECK(badSize.reason == UNetValidateReason::BadSize);

		// v17r58l: Real #394 graph-probe constants for 1080p, 1440p, 4K (padded encoder + true half-res decoder)
		{
			struct RealCase { uint32_t w[kUNetSteps]; uint32_t h[kUNetSteps]; };
			const RealCase kRealCases[] = {
				// 1080p: base 1024x544, target 960x540
				{{1024,512,256,128,64, 120,120, 240,240, 480,480, 960},
				 { 544,272,136, 68,34,  68, 68, 135,135, 270,270, 540}},
				// 1440p: base 1280x736, target 1280x720
				{{1280,640,320,160,80, 160,160, 320,320, 640,640, 1280},
				 { 736,368,184, 92,46,  90, 90, 180,180, 360,360,  720}},
				// 4K: base 2048x1088, target 1920x1080
				{{2048,1024,512,256,128, 240,240, 480,480, 960,960, 1920},
				 {1088, 544,272,136, 68, 135,135, 270,270, 540,540, 1080}},
			};
			for (const auto& rc : kRealCases)
			{
				uint32_t rw[kUNetSteps]{}, rh[kUNetSteps]{};
				const auto vr = ValidateUNetChainDetailed(layers, rc.w, rc.h, rw, rh);
				CHECK(vr.ok && vr.reason == UNetValidateReason::Ok);
				CHECK(rw[11] == rc.w[11] && rh[11] == rc.h[11]);
				uint32_t dw[kUNetSteps]{}, dh[kUNetSteps]{};
				CHECK(ComputeUNetDims(rc.w[0], rc.h[0], rc.w[11], rc.h[11], dw, dh));
				for (uint32_t i = 0; i < kUNetSteps; ++i)
					CHECK(rw[i] == dw[i] && rh[i] == dh[i]);
			}
			// 1-unit mismatch at step 7 (cb391582) on 1440p must be rejected
			auto bad1440H = std::array<uint32_t, kUNetSteps>{736,368,184,92,46, 90,90, 181,180, 360,360, 720};
			uint32_t bw[kUNetSteps]{}, bh[kUNetSteps]{};
			const auto vBad7 = ValidateUNetChainDetailed(layers, kRealCases[1].w, bad1440H, bw, bh);
			CHECK(!vBad7.ok && vBad7.reason == UNetValidateReason::ShapeMismatch);
			CHECK(vBad7.step == 7u && vBad7.gotH == 181u && vBad7.wantH == 180u);
			// Target larger than padded base must be rejected
			auto badTargetW = std::array<uint32_t, kUNetSteps>{1280,640,320,160,80, 160,160, 320,320, 640,640, 1281};
			const auto vBadTgt = ValidateUNetChainDetailed(layers, badTargetW, kRealCases[1].h, bw, bh);
			CHECK(!vBadTgt.ok && vBadTgt.reason == UNetValidateReason::ShapeMismatch && vBadTgt.step == 11u);
		}

		// BadBaseExtent
		auto cwZero = cw;
		cwZero[0] = 0u;
		const auto badBase = ValidateUNetChainDetailed(layers, cwZero, ch, outW, outH);
		CHECK(!badBase.ok);
		CHECK(badBase.reason == UNetValidateReason::BadBaseExtent);
		CHECK(badBase.step == 0u);

		// LayerMismatch at step 5
		auto badLayers = layers;
		badLayers[5] = 99u;
		const auto lm = ValidateUNetChainDetailed(badLayers, cw, ch, outW, outH);
		CHECK(!lm.ok);
		CHECK(lm.reason == UNetValidateReason::LayerMismatch);
		CHECK(lm.step == 5u);
		CHECK(lm.gotLayer == 99u);
		CHECK(lm.wantLayer == kUNetDefs[5].layerIdx);

		// ShapeMismatch at step 7
		auto badCw = cw;
		badCw[7] = 123u;
		const auto sm = ValidateUNetChainDetailed(layers, badCw, ch, outW, outH);
		CHECK(!sm.ok);
		CHECK(sm.reason == UNetValidateReason::ShapeMismatch);
		CHECK(sm.step == 7u);
		CHECK(sm.gotW == 123u);
		CHECK(sm.wantW == cw[7]);

		// UNetChainDiagTracker: one-shot dedup per reject reason, counters, and 300-execute periodic summary.
		UNetChainDiagTracker tr;
		for (uint8_t r = 0; r < static_cast<uint8_t>(UNetDiagReject::Count); ++r)
		{
			const auto reason = static_cast<UNetDiagReject>(r);
			CHECK(tr.ShouldLogReject(reason));
			CHECK(!tr.ShouldLogReject(reason));
			CHECK(UNetDiagRejectName(reason)[0] != '\0');
		}
		tr.NoteCaptureStart();
		tr.NoteCaptureStart();
		tr.NoteCaptureCompleted();
		tr.NoteValidatePassed();
		CHECK(tr.captureStarts == 2u);
		CHECK(tr.captureCompleted == 1u);
		CHECK(tr.validatePassed == 1u);

		// Periodic summary fires strictly at multiples of 300 while inactive, and stops once active.
		int summaries = 0;
		for (uint32_t e = 1; e <= 600; ++e)
		{
			const bool fire = tr.NoteExecute(false);
			CHECK(fire == (e == 300u || e == 600u));
			if (fire) ++summaries;
		}
		CHECK(summaries == 2);
		CHECK(tr.executesSeen == 600u);
		for (uint32_t e = 0; e < 400; ++e)
			CHECK(!tr.NoteExecute(true));
		CHECK(tr.executesSeen == 600u);

		tr.Reset();
		CHECK(tr.executesSeen == 0u);
		CHECK(tr.captureStarts == 0u);
		CHECK(tr.ShouldLogReject(UNetDiagReject::NoRootSig));
	}

	// v17r58i: RDNA 2 default stock route policy (A/B wins over env & default; RDNA 3/4 unchanged).
	{
		using VulkanPolicy::AmdArch;
		using VulkanPolicy::EffectiveD3D12ExecRoute;
		using VulkanPolicy::ResolveEffectiveD3D12ExecRoute;

		// RDNA 2 default -> Stock
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna2, false, false, false, 2u) == EffectiveD3D12ExecRoute::Stock);
		// RDNA 2 with XEFG_RDNA2_DOT4=1 -> Dot4
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna2, false, true, false, 2u) == EffectiveD3D12ExecRoute::Dot4);
		// RDNA 2 with active A/B route=dot4 overrides default Stock
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna2, false, false, true, 1u) == EffectiveD3D12ExecRoute::Dot4);
		// RDNA 2 with active A/B route=stock overrides XEFG_RDNA2_DOT4=1
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna2, false, true, true, 0u) == EffectiveD3D12ExecRoute::Stock);
		// RDNA 3 unchanged: native -> Native, non-native -> Dot4 regardless of rdna2Dot4EnvOn
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna3, true, false, false, 2u) == EffectiveD3D12ExecRoute::Native);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna3, true, true, false, 2u) == EffectiveD3D12ExecRoute::Native);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna3, false, false, false, 2u) == EffectiveD3D12ExecRoute::Dot4);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna3, false, true, false, 2u) == EffectiveD3D12ExecRoute::Dot4);
		// RDNA 4 unchanged: native -> Native, non-native -> Dot4 regardless of rdna2Dot4EnvOn
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna4, true, false, false, 2u) == EffectiveD3D12ExecRoute::Native);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna4, true, true, false, 2u) == EffectiveD3D12ExecRoute::Native);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna4, false, false, false, 2u) == EffectiveD3D12ExecRoute::Dot4);
		// A/B on RDNA 3/4 still selects Stock / Dot4 / Native cleanly
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna4, true, false, true, 0u) == EffectiveD3D12ExecRoute::Stock);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna4, true, false, true, 1u) == EffectiveD3D12ExecRoute::Dot4);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna4, true, false, true, 2u) == EffectiveD3D12ExecRoute::Native);
		CHECK(ResolveEffectiveD3D12ExecRoute(AmdArch::Rdna3, false, false, true, 2u) == EffectiveD3D12ExecRoute::Dot4);
	}

	// v17r58j: U-Net capture survival across per-layer stock fallback + shape_reject bitmask dedup.
	{
		using xefg_unet_chain::ShouldPreserveUNetCaptureOnStockFallback;
		using xefg_unet_chain::ShapeRejectLayerBit;

		CHECK(ShouldPreserveUNetCaptureOnStockFallback(true, true));
		CHECK(!ShouldPreserveUNetCaptureOnStockFallback(true, false));
		CHECK(!ShouldPreserveUNetCaptureOnStockFallback(false, true));
		CHECK(!ShouldPreserveUNetCaptureOnStockFallback(false, false));

		CHECK(ShapeRejectLayerBit(0u) == 0u);
		CHECK(ShapeRejectLayerBit(1u) == 1u);
		CHECK(ShapeRejectLayerBit(17u) == (1u << 16u));
		CHECK(ShapeRejectLayerBit(32u) == (1u << 31u));
		CHECK(ShapeRejectLayerBit(33u) == 0u);
	}

	// v17r58m: Live per-layer WMMA disable mask policy (ParseWmmaLayerOff, WmmaLayerNativeEnabled, FormatWmmaLayerOffJson).
	{
		using namespace xefg_wmma_mask;
		std::vector<std::string> unk;
		CHECK(ParseWmmaLayerOff("34517926, 55e5d6b9 ,3453044", &unk) == 0x1C000u);
		CHECK(unk.empty());
		CHECK(ParseWmmaLayerOff("off=34517926, 55e5d6b9 ,3453044\n", &unk) == 0x1C000u);
		CHECK(unk.empty());
		CHECK(ParseWmmaLayerOff("flow", &unk) == 0x1F800u && unk.empty());
		CHECK(ParseWmmaLayerOff("unet", &unk) == 0x7FFu && unk.empty());
		CHECK(ParseWmmaLayerOff("suspect", &unk) == 0x1C000u && unk.empty());
		CHECK(ParseWmmaLayerOff("all", &unk) == 0x1FFFFu && unk.empty());
		CHECK(ParseWmmaLayerOff("none", &unk) == 0u && unk.empty());
		CHECK(ParseWmmaLayerOff("# comment\noff=SUSPECT # inline", &unk) == 0x1C000u && unk.empty());
		CHECK(ParseWmmaLayerOff("\xEF\xBB\xBFoff=suspect\r\n", &unk) == 0x1C000u && unk.empty());
		CHECK(ParseWmmaLayerOff("zz,12345678", &unk) == 0u);
		CHECK(unk.size() == 2u && unk[0] == "zz" && unk[1] == "12345678");
		// Boundary checks: layer 0 and 18 must return false safely
		CHECK(!WmmaLayerNativeEnabled(0u, 0u));
		CHECK(!WmmaLayerNativeEnabled(0u, 18u));
		CHECK(WmmaLayerNativeEnabled(0u, 1u));
		CHECK(WmmaLayerNativeEnabled(0u, 17u));
		CHECK(!WmmaLayerNativeEnabled(0x1C000u, 15u));
		CHECK(!WmmaLayerNativeEnabled(0x1C000u, 16u));
		CHECK(!WmmaLayerNativeEnabled(0x1C000u, 17u));
		CHECK(WmmaLayerNativeEnabled(0x1C000u, 14u));
		CHECK(WmmaLayerNativeEnabled(0x1C000u, 1u));
		const auto js = FormatWmmaLayerOffJson(0x1C000u, "file", {});
		CHECK(js == "\"off\":\"0x1C000\",\"layers\":[\"55e5d6b9\",\"34517926\",\"3453044\"],\"source\":\"file\",\"unknown\":[]");
	}

	// v17r58o (Part C): LayerBenchPolicy real-shape graph verification helpers.
	{
		using namespace xefg_layer_bench;
		VerifyDataMode dm{};
		CHECK(ParseVerifyDataMode("random", dm) && dm == VerifyDataMode::Random);
		CHECK(ParseVerifyDataMode("saturate", dm) && dm == VerifyDataMode::Saturate);
		CHECK(ParseVerifyDataMode("edge", dm) && dm == VerifyDataMode::Edge);
		CHECK(!ParseVerifyDataMode("invalid", dm));
		CHECK(std::string(VerifyDataModeName(VerifyDataMode::Saturate)) == "saturate");

		// ParseResourceSlotToken including commas inside debugName and fmt
		uint32_t tp = 99, sl = 99, w = 0, h = 0, fmt = 99;
		CHECK(ParseResourceSlotToken("p0[2]=0xABCDEF(my,weird,name,320x184,fmt=61)", tp, sl, w, h, fmt));
		CHECK(tp == 0u && sl == 2u && w == 320u && h == 184u && fmt == 61u);
		CHECK(ParseResourceSlotToken("p0[2]=0x1(flow_buf,2688x1,fmt=0)", tp, sl, w, h, fmt));
		CHECK(tp == 0u && sl == 2u && w == 2688u && h == 1u && fmt == 0u);
		CHECK(!ParseResourceSlotToken("bad_token", tp, sl, w, h, fmt));
		CHECK(!ParseResourceSlotToken("p0[0]=0x1(name,0x180,fmt=10)", tp, sl, w, h, fmt));

		// ParseGraphVerifyCases:
		// - U-Net Pool 198d6bf8 uses p0[2] for UAV (320x184, not 320x192)
		// - Flow 3459485 uses p0[0] fmt=17, p0[1] UAV, p0[2] buffer 2688x1 fmt=0
		// - Decoder 748b0baf uses p0[0]=in, p0[1]=skip, p0[2]=UAV
		const std::string fakeGraph =
			"# XeFgGraphProbe 2560x1440 f=1\n"
			"idx\tname\tgroup\tmode\tgx\tgy\tgz\tbarriers\tticks\tus\tp90\troot_consts\tsrv\tuav\n"
			"0\t198d6bf8\tPool\tstock\t80\t12\t1\t-\t0\t10.0\t11.0\t320,184,0,0\tp0[0]=0x1(in,640x368,fmt=61);p0[1]=0x1(in,640x368,fmt=61)\tp0[2]=0x2(out,320x184,fmt=61)\n"
			"1\t3459485\tFlow\tstock\t20\t12\t7\t-\t0\t10.0\t11.0\t160,90,0,0\tp0[0]=0x3(in,160x90,fmt=17);p0[2]=0x4(buf,2688x1,fmt=0);p1[0]=0x5(w,1024x1,fmt=0)\tp0[1]=0x6(out,160x90,fmt=17)\n"
			"2\t3459485\tFlow\tstock\t20\t12\t7\t-\t0\t10.0\t11.0\t160,90,0,0\tp0[0]=0x3(in,160x90,fmt=17);p0[2]=0x4(buf,2688x1,fmt=0);p1[0]=0x5(w,1024x1,fmt=0)\tp0[1]=0x6(out,160x90,fmt=17)\n"
			"3\t748b0baf\tDecoder\tstock\t10\t12\t1\t-\t0\t20.0\t22.0\t160,90,0,0\tp0[0]=0x7(in,80x46,fmt=61);p0[1]=0x8(skip,160x92,fmt=61)\tp0[2]=0x9(out,160x90,fmt=61)\n"
			"\n"
			"# SUMMARY\n";
		const auto cases = ParseGraphVerifyCases(fakeGraph);
		CHECK(cases.size() == 3u);
		CHECK(cases[0].program == "198d6bf8" && cases[0].inW == 640u && cases[0].inH == 368u && cases[0].outW == 320u && cases[0].outH == 184u);
		CHECK(cases[1].program == "3459485" && cases[1].inW == 160u && cases[1].inH == 90u && cases[1].outW == 160u && cases[1].outH == 90u);
		CHECK(cases[1].bindings.size() == 4u);
		CHECK(cases[1].bindings[0].tableParam == 0u && cases[1].bindings[0].slotIndex == 0u && cases[1].bindings[0].fmt == 17u && !cases[1].bindings[0].isBuffer);
		CHECK(cases[1].bindings[1].tableParam == 0u && cases[1].bindings[1].slotIndex == 2u && cases[1].bindings[1].w == 2688u && cases[1].bindings[1].isBuffer);
		CHECK(cases[1].bindings[3].tableParam == 0u && cases[1].bindings[3].slotIndex == 1u && cases[1].bindings[3].isUav && cases[1].bindings[3].fmt == 17u);
		CHECK(cases[2].program == "748b0baf" && cases[2].inW == 80u && cases[2].inH == 46u && cases[2].skipW == 160u && cases[2].skipH == 92u && cases[2].outW == 160u && cases[2].outH == 90u);

		// EvaluateVerifyTexelDiff: exact match, interior mismatch (edge_only=0), and final-tile mismatch (edge_only=1)
		const uint32_t W = 20u, H = 20u, S = 1u, BPT = 4u;
		const uint64_t offs[1]{ 0u };
		const uint32_t pitches[1]{ W * BPT };
		std::vector<uint8_t> ref(W * H * BPT, 10u);
		std::vector<uint8_t> cand = ref;
		auto d0 = EvaluateVerifyTexelDiff(ref.data(), offs, pitches, cand.data(), offs, pitches, W, H, S, BPT, 8u, 8u);
		CHECK(d0.match && d0.diffTexels == 0u && d0.totalTexels == 400u && d0.maxAbs == 0u && !d0.edgeOnly);

		cand[(5u * W + 18u) * BPT + 1u] = 25u;
		auto dEdge = EvaluateVerifyTexelDiff(ref.data(), offs, pitches, cand.data(), offs, pitches, W, H, S, BPT, 8u, 8u);
		CHECK(!dEdge.match && dEdge.diffTexels == 1u && dEdge.maxAbs == 15u);
		CHECK(dEdge.firstX == 18u && dEdge.firstY == 5u && dEdge.firstZ == 0u && dEdge.edgeOnly);

		cand[(3u * W + 2u) * BPT + 0u] = 50u;
		auto dInt = EvaluateVerifyTexelDiff(ref.data(), offs, pitches, cand.data(), offs, pitches, W, H, S, BPT, 8u, 8u);
		CHECK(!dInt.match && dInt.diffTexels == 2u && dInt.maxAbs == 40u);
		CHECK(dInt.firstX == 2u && dInt.firstY == 3u && dInt.firstZ == 0u && !dInt.edgeOnly);

		// FormatLayerVerifyTsv: ok vs skipped_reject
		const std::string tsv = FormatLayerVerifyTsv({
			{ "34517926", "320x181", 20u, 12u, 4u, "amd_ext", "random", "ok", true, 0u, 231680u, 0u, "-", false },
			{ "748b0baf", "160x90", 10u, 12u, 1u, "amd_ext", "edge", "skipped_reject", false, 0u, 14400u, 0u, "-", false },
		}, "hdr");
		CHECK(tsv.find("# hdr\n") == 0u);
		CHECK(tsv.find("34517926\t320x181\t20\t12\t4\tamd_ext\trandom\tok\t1\t0\t231680\t0\t-\t-\n") != std::string::npos);
		CHECK(tsv.find("748b0baf\t160x90\t10\t12\t1\tamd_ext\tedge\tskipped_reject\t-\t0\t14400\t0\t-\t-\n") != std::string::npos);
	}

	// v17r58p: ExtractRts0 from DXBC container vs raw serialized RS vs missing/truncated DXBC.
	{
		using xefg_layer_bench::ExtractRts0;
		auto pushU32 = [](std::vector<uint8_t>& v, uint32_t x) {
			v.push_back(uint8_t(x & 0xFFu));
			v.push_back(uint8_t((x >> 8u) & 0xFFu));
			v.push_back(uint8_t((x >> 16u) & 0xFFu));
			v.push_back(uint8_t((x >> 24u) & 0xFFu));
		};

		// Valid DXBC with 2 chunks: SFI0 (4B) + RTS0 (12B payload)
		std::vector<uint8_t> dxbc{ 'D','X','B','C' };
		dxbc.resize(28u, 0u);
		pushU32(dxbc, 2u); // numChunks at 28
		const uint32_t off0 = 32u + 8u;       // 40
		const uint32_t off1 = off0 + 8u + 4u; // 52
		pushU32(dxbc, off0);
		pushU32(dxbc, off1);
		// Chunk 0: SFI0
		dxbc.insert(dxbc.end(), { 'S','F','I','0' });
		pushU32(dxbc, 4u);
		pushU32(dxbc, 0x11223344u);
		// Chunk 1: RTS0 (12-byte payload)
		dxbc.insert(dxbc.end(), { 'R','T','S','0' });
		pushU32(dxbc, 12u);
		const std::vector<uint8_t> payload{ 2,0,0,0, 3,0,0,0, 24,0,0,0 };
		dxbc.insert(dxbc.end(), payload.begin(), payload.end());

		const auto got = ExtractRts0(dxbc);
		CHECK(got.size() == payload.size());
		CHECK(std::equal(got.begin(), got.end(), payload.begin(), payload.end()));

		// Truncated DXBC (missing last byte of RTS0 payload) -> empty
		std::vector<uint8_t> trunc = dxbc;
		trunc.pop_back();
		CHECK(ExtractRts0(trunc).empty());

		// DXBC without RTS0 chunk -> empty
		std::vector<uint8_t> noRts{ 'D','X','B','C' };
		noRts.resize(28u, 0u);
		pushU32(noRts, 1u);
		pushU32(noRts, 36u);
		noRts.insert(noRts.end(), { 'S','F','I','0' });
		pushU32(noRts, 4u);
		pushU32(noRts, 0u);
		CHECK(ExtractRts0(noRts).empty());

		// Raw serialized RS (non-DXBC) -> returned unchanged
		CHECK(ExtractRts0(payload).size() == payload.size());
		CHECK(ExtractRts0(payload).data() == payload.data());
	}

	// v17r58q: UpstreamParityFlags, NeedsHdrBootstrapReinit disable toggle, and FormatUpstreamParityLog.
	{
		using VulkanPolicy::UpstreamParityFlags;
		using VulkanPolicy::FormatUpstreamParityLog;
		using VulkanPolicy::NeedsHdrBootstrapReinit;
		using VulkanPolicy::Dxgi::R10G10B10A2Unorm;

		UpstreamParityFlags def{};
		CHECK(!def.AnyDisabled());
		CHECK(FormatUpstreamParityLog(def) == "upstream_parity \"hdr_bootstrap\":true,\"model_port\":true,\"input_clamp\":true,\"residency_patch\":true");

		UpstreamParityFlags one{ true, false, false, false };
		CHECK(one.AnyDisabled());
		CHECK(FormatUpstreamParityLog(one) == "upstream_parity \"hdr_bootstrap\":false,\"model_port\":true,\"input_clamp\":true,\"residency_patch\":true");

		UpstreamParityFlags all{ true, true, true, true };
		CHECK(all.AnyDisabled());
		CHECK(FormatUpstreamParityLog(all) == "upstream_parity \"hdr_bootstrap\":false,\"model_port\":false,\"input_clamp\":false,\"residency_patch\":false");

		CHECK(NeedsHdrBootstrapReinit(R10G10B10A2Unorm, 5u, false, false));
		CHECK(!NeedsHdrBootstrapReinit(R10G10B10A2Unorm, 5u, false, true));
		CHECK(!NeedsHdrBootstrapReinit(R10G10B10A2Unorm, 1u, false, false));
		CHECK(!NeedsHdrBootstrapReinit(R10G10B10A2Unorm, 5u, true, false));
	}

	// v17r58r: ModelPortPolicy skip mask, address range overlap, and shared-edit formatting.
	{
		using namespace xefg_model_port;
		std::vector<std::string> unk;
		const uint32_t m1 = ParseModelPortSkip("tensor_fmt, sched", &unk);
		CHECK(unk.empty());
		CHECK(IsGroupSkipped(m1, EditGroup::TensorFmt));
		CHECK(IsGroupSkipped(m1, EditGroup::SchedT4));
		CHECK(IsGroupSkipped(m1, EditGroup::SchedT5));
		CHECK(IsGroupSkipped(m1, EditGroup::SchedT6));
		CHECK(IsGroupSkipped(m1, EditGroup::SchedT7));
		CHECK(!IsGroupSkipped(m1, EditGroup::StrideT6));
		CHECK(!IsGroupSkipped(m1, EditGroup::Graph));

		{
			std::vector<std::string> unkAll;
			CHECK(ParseModelPortSkip("all", &unkAll) == AllEditGroupsMask && unkAll.empty());
			CHECK(AllEditGroupsMask == 0x3FFu);
			CHECK(IsGroupSkipped(ParseModelPortSkip("ALL"), EditGroup::Graph) && IsGroupSkipped(ParseModelPortSkip("all"), EditGroup::Id));
		}
		const uint32_t m2 = ParseModelPortSkip(" ID , recon_tex , bad_tok , stride_t6 ", &unk);
		CHECK(unk.size() == 1u && unk[0] == "bad_tok");
		CHECK(IsGroupSkipped(m2, EditGroup::Id));
		CHECK(IsGroupSkipped(m2, EditGroup::ReconTex));
		CHECK(IsGroupSkipped(m2, EditGroup::StrideT6));
		CHECK(!IsGroupSkipped(m2, EditGroup::Tables12));

		CHECK(SchedGroupForTable(4u) == EditGroup::SchedT4);
		CHECK(SchedGroupForTable(5u) == EditGroup::SchedT5);
		CHECK(SchedGroupForTable(6u) == EditGroup::SchedT6);
		CHECK(SchedGroupForTable(7u) == EditGroup::SchedT7);

		const std::vector<AddressRange> ranges{
			{ 0x1000u, 0x1080u, "fallback_tensor_vec_t5" },
			{ 0x2000u, 0x2110u, "fallback_node_t6" },
		};
		CHECK(FindOverlappingRange(ranges, 0x0FFCu, 4u) == nullptr);
		CHECK(FindOverlappingRange(ranges, 0x1080u, 4u) == nullptr);
		const auto* ov1 = FindOverlappingRange(ranges, 0x1020u, 4u);
		CHECK(ov1 != nullptr && ov1->tag == "fallback_tensor_vec_t5");
		const auto* ov2 = FindOverlappingRange(ranges, 0x1FFEu, 4u);
		CHECK(ov2 != nullptr && ov2->tag == "fallback_node_t6");

		const auto ev = FormatSharedEditEvent(EditGroup::TensorFmt, 5u, "i17", 32u, "fallback_tensor_vec_t5", true);
		CHECK(ev == "\"group\":\"tensor_fmt\",\"table\":5,\"key\":\"i17\",\"field\":32,\"owner\":\"fallback_tensor_vec_t5\",\"cow\":true");
	}

	// v17r58s: ShouldOverrideRootSignature gate (must return false when routeEnabled=false, e.g. DP4a model 18).
	{
		CHECK(VulkanPolicy::ShouldOverrideRootSignature(true, true, true, 1u));
		CHECK(VulkanPolicy::ShouldOverrideRootSignature(true, true, true, 17u));
		CHECK(!VulkanPolicy::ShouldOverrideRootSignature(true, true, false, 1u));
		CHECK(!VulkanPolicy::ShouldOverrideRootSignature(true, true, false, 17u));
		CHECK(!VulkanPolicy::ShouldOverrideRootSignature(false, true, true, 1u));
		CHECK(!VulkanPolicy::ShouldOverrideRootSignature(true, false, true, 1u));
		CHECK(!VulkanPolicy::ShouldOverrideRootSignature(true, true, true, 0u));
		CHECK(!VulkanPolicy::ShouldOverrideRootSignature(false, false, false, 0u));
	}

	// v17r58u: ColorFormatClass, CheckHudlessCompatibility, ResolveOutputInterpolatedSubrect, IsStrictSubrect
	{
		using C = VulkanPolicy::ColorFormatClass;
		using R = VulkanPolicy::HudlessMismatchReason;

		// DXGI: R8G8B8A8 and B8G8R8A8 (including SRGB/TYPELESS/X8) share Sdr8 class
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(28u) == C::Sdr8);  // R8G8B8A8_UNORM
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(29u) == C::Sdr8);  // R8G8B8A8_UNORM_SRGB
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(87u) == C::Sdr8);  // B8G8R8A8_UNORM
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(91u) == C::Sdr8);  // B8G8R8A8_UNORM_SRGB
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(88u) == C::Sdr8);  // B8G8R8X8_UNORM
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(24u, false) == C::Sdr10);
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(24u, true) == C::Hdr10);
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(10u) == C::Fp16);
		CHECK(VulkanPolicy::ClassifyDxgiColorFormat(0u) == C::Unknown);

		// Vulkan: R8G8B8A8 and B8G8R8A8 share Sdr8 class
		CHECK(VulkanPolicy::ClassifyVkColorFormat(37u) == C::Sdr8);    // VK_FORMAT_R8G8B8A8_UNORM
		CHECK(VulkanPolicy::ClassifyVkColorFormat(43u) == C::Sdr8);    // VK_FORMAT_R8G8B8A8_SRGB
		CHECK(VulkanPolicy::ClassifyVkColorFormat(44u) == C::Sdr8);    // VK_FORMAT_B8G8R8A8_UNORM
		CHECK(VulkanPolicy::ClassifyVkColorFormat(50u) == C::Sdr8);    // VK_FORMAT_B8G8R8A8_SRGB
		CHECK(VulkanPolicy::ClassifyVkColorFormat(51u) == C::Sdr8);    // VK_FORMAT_A8B8G8R8_UNORM_PACK32
		CHECK(VulkanPolicy::ClassifyVkColorFormat(57u) == C::Sdr8);    // VK_FORMAT_A8B8G8R8_SRGB_PACK32
		CHECK(VulkanPolicy::ClassifyVkColorFormat(58u, false) == C::Sdr10);
		CHECK(VulkanPolicy::ClassifyVkColorFormat(64u, true) == C::Hdr10);
		CHECK(VulkanPolicy::ClassifyVkColorFormat(97u) == C::Fp16);

		// Compatibility matrix
		CHECK(VulkanPolicy::CheckHudlessCompatibility(
			VulkanPolicy::ClassifyDxgiColorFormat(28u), 28u, 2560u, 1440u,
			VulkanPolicy::ClassifyDxgiColorFormat(87u), 87u, 2560u, 1440u) == R::None);
		CHECK(VulkanPolicy::CheckHudlessCompatibility(
			VulkanPolicy::ClassifyVkColorFormat(37u), 37u, 1920u, 1080u,
			VulkanPolicy::ClassifyVkColorFormat(51u), 51u, 1920u, 1080u) == R::None);
		// Identical Unknown raw formats (e.g. DXGI R11G11B10_FLOAT=26 or R16G16B16A16_UNORM=11) stay compatible
		CHECK(VulkanPolicy::CheckHudlessCompatibility(C::Unknown, 26u, 2560u, 1440u, C::Unknown, 26u, 2560u, 1440u) == R::None);
		CHECK(VulkanPolicy::CheckHudlessCompatibility(C::Unknown, 26u, 2560u, 1440u, C::Sdr8, 28u, 2560u, 1440u) == R::FormatClass);
		CHECK(VulkanPolicy::CheckHudlessCompatibility(C::Fp16, 10u, 2560u, 1440u, C::Hdr10, 24u, 2560u, 1440u) == R::FormatClass);
		CHECK(VulkanPolicy::CheckHudlessCompatibility(C::Sdr8, 28u, 1280u, 720u, C::Sdr8, 28u, 2560u, 1440u) == R::Size);
		CHECK(VulkanPolicy::CheckHudlessCompatibility(C::Fp16, 10u, 1280u, 720u, C::Sdr8, 28u, 2560u, 1440u) == R::FormatClassAndSize);
		CHECK(std::string_view(VulkanPolicy::HudlessMismatchReasonName(R::FormatClassAndSize)) == "format_class|size");

		// OutputInterpolatedSubrect fallback & clamping
		const VulkanPolicy::Subrect2D bb{ 16u, 32u, 1920u, 1080u };
		const auto rFallback = VulkanPolicy::ResolveOutputInterpolatedSubrect(
			0u, 0u, 0u, 0u, false, false, false, false, bb, 2560u, 1440u);
		CHECK(rFallback == bb);
		CHECK(VulkanPolicy::IsStrictSubrect(rFallback, 2560u, 1440u));

		// Explicit OutputInterpolatedSubrect overrides BackbufferSubrect
		const auto rExplicit = VulkanPolicy::ResolveOutputInterpolatedSubrect(
			0u, 100u, 2560u, 1240u, true, true, true, true, bb, 2560u, 1440u);
		CHECK((rExplicit == VulkanPolicy::Subrect2D{ 0u, 100u, 2560u, 1240u }));
		CHECK(VulkanPolicy::IsStrictSubrect(rExplicit, 2560u, 1440u));

		// Full-screen subrect is not strict
		const VulkanPolicy::Subrect2D full{ 0u, 0u, 2560u, 1440u };
		CHECK(!VulkanPolicy::IsStrictSubrect(full, 2560u, 1440u));

		// Out-of-bounds base clamps cleanly to full output resource
		const auto rOob = VulkanPolicy::ResolveOutputInterpolatedSubrect(
			3000u, 0u, 100u, 100u, true, true, true, true, bb, 2560u, 1440u);
		CHECK(rOob == full);
	}

	// v17r59a: NGXHandle shared IDs (< 1,000,000 + wrap), ShareFlowsMode selection, foreign FG mod matching
	{
		std::set<uint32_t> seenIds;
		std::atomic_uint32_t counter{ 0u };
		for (int i = 0; i < 64; ++i)
		{
			const uint32_t id = NextNGXHandleId(counter);
			const NGXHandleApi api = (i % 2 == 0) ? NGXHandleApi::D3D12 : NGXHandleApi::Vulkan;
			const NGXHandle h{ id, api };
			CHECK(h.Id >= 1u && h.Id < NGX_HANDLE_MAX_ID);
			CHECK(seenIds.insert(h.Id).second);
			CHECK(IsVulkanHandle(&h) == (api == NGXHandleApi::Vulkan));
		}
		CHECK(!IsVulkanHandle(nullptr));

		// Wraparound check: 999,998 -> 999,999 -> 1 (always strictly < 1,000,000)
		std::atomic_uint32_t wrapCounter{ NGX_HANDLE_MAX_ID - 3u };
		CHECK(NextNGXHandleId(wrapCounter) == NGX_HANDLE_MAX_ID - 2u);
		CHECK(NextNGXHandleId(wrapCounter) == NGX_HANDLE_MAX_ID - 1u);
		CHECK(NextNGXHandleId(wrapCounter) == 1u);
		CHECK(NextNGXHandleId(wrapCounter) == 2u);

		// Shared allocator across D3D12 and Vulkan
		const uint32_t s1 = AllocateSharedNGXHandleId();
		const uint32_t s2 = AllocateSharedNGXHandleId();
		CHECK(s1 >= 1u && s1 < NGX_HANDLE_MAX_ID);
		CHECK(s2 >= 1u && s2 < NGX_HANDLE_MAX_ID);
		CHECK(s2 == (s1 % (NGX_HANDLE_MAX_ID - 1u)) + 1u);

		// ShareFlowsMode selection: PerFrame on DX12 nvngx, PerBatch on Vulkan and DX12 host
		CHECK(ExecuteGuard::SelectShareFlowsMode(false, false) == ExecuteGuard::ShareFlowsMode::PerFrame);
		CHECK(ExecuteGuard::SelectShareFlowsMode(true, false) == ExecuteGuard::ShareFlowsMode::PerBatch);
		CHECK(ExecuteGuard::SelectShareFlowsMode(false, true) == ExecuteGuard::ShareFlowsMode::PerBatch);
		CHECK(ExecuteGuard::SelectShareFlowsMode(true, true) == ExecuteGuard::ShareFlowsMode::PerBatch);

		// Foreign FG mod detection
		CHECK(ExecuteGuard::MatchForeignMfgModule(L"MFGUnlocker.dll"));
		CHECK(ExecuteGuard::MatchForeignMfgModule(L"C:\\Games\\mods\\RTXMFG_v2.dll"));
		CHECK(ExecuteGuard::MatchForeignMfgModule(L"mfgunlock-standalone.addon64"));
		CHECK(ExecuteGuard::MatchForeignMfgModule(L"rtx-encore.dll"));
		CHECK(ExecuteGuard::MatchForeignMfgModule(L"DLSSG-Transfusion.dll"));
		CHECK(!ExecuteGuard::MatchForeignMfgModule(L"dlssg_to_xefg_intel_is_better.dll"));
		CHECK(!ExecuteGuard::MatchForeignMfgModule(L"libxess_fg.dll"));
		CHECK(!ExecuteGuard::MatchForeignMfgModule(L"nvngx_dlssg.dll"));
		CHECK(!ExecuteGuard::MatchForeignMfgModule(L""));
	}

	// v17r59c-1: PacingPolicy::SelectPacingMode
	{
		using namespace Pacing;
		const DriverCaps allCaps{ true, true, true };
		const DriverCaps noCaps{ false, false, false };
		const UserSettings autoUser{};

		// 1. VSync on: Streamline (NvngxDx12), XefgNative (Host), CpuPacer (Vulkan - never XefgNative)
		for (uint32_t vendor : { kVendorNvidia, kVendorAmd, kVendorIntel })
		{
			for (uint32_t fg : { 2u, 3u, 4u })
			{
				CHECK(SelectPacingMode(PacingRoute::NvngxDx12, vendor, GpuArch::Rdna4, fg, true, allCaps, autoUser) == PacingMode::Streamline);
				CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, vendor, GpuArch::Rdna4, fg, true, allCaps, autoUser) == PacingMode::XefgNative);
				CHECK(SelectPacingMode(PacingRoute::Vulkan, vendor, GpuArch::Rdna4, fg, true, allCaps, autoUser) == PacingMode::CpuPacer);
			}
		}

		// 2. Host DX12: NVIDIA with flip metering -> FlipQueueNvMetered; AMD -> FlipQueue; Intel -> XefgNative unless FlipQueue forced
		// v17r59c-2: DX12 host defaults to HostPresentWait at 3x+ on NVIDIA & AMD, and XefgNative at 2x
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, autoUser) == PacingMode::HostPresentWait);
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorNvidia, GpuArch::Nvidia, 3u, false, noCaps, autoUser) == PacingMode::HostPresentWait);
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorNvidia, GpuArch::Nvidia, 2u, false, allCaps, autoUser) == PacingMode::XefgNative);
		UserSettings noNvMeter = autoUser;
		noNvMeter.disableNvFlipMetering = true;
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, noNvMeter) == PacingMode::HostPresentWait);
		CHECK(ShouldUseNvFlipMetering(PacingMode::HostPresentWait, kVendorNvidia, false, allCaps, autoUser));
		CHECK(!ShouldUseNvFlipMetering(PacingMode::HostPresentWait, kVendorNvidia, false, noCaps, autoUser));
		CHECK(!ShouldUseNvFlipMetering(PacingMode::HostPresentWait, kVendorNvidia, false, allCaps, noNvMeter));
		CHECK(!ShouldUseNvFlipMetering(PacingMode::HostPresentWait, kVendorNvidia, true, allCaps, autoUser));
		CHECK(!ShouldUseNvFlipMetering(PacingMode::HostPresentWait, kVendorAmd, false, allCaps, autoUser));
		UserSettings fmOff = autoUser;
		fmOff.flipMetering = FlipMeteringUserMode::Off;
		CHECK(!ShouldUseNvFlipMetering(PacingMode::HostPresentWait, kVendorNvidia, false, allCaps, fmOff));
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorAmd, GpuArch::Rdna4, 2u, false, allCaps, autoUser) == PacingMode::XefgNative);
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorAmd, GpuArch::Rdna4, 3u, false, allCaps, autoUser) == PacingMode::HostPresentWait);
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorAmd, GpuArch::Rdna4, 4u, false, allCaps, autoUser) == PacingMode::HostPresentWait);
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorIntel, GpuArch::Intel, 3u, false, allCaps, autoUser) == PacingMode::XefgNative);
		UserSettings forceFlip = autoUser;
		forceFlip.mode = PacingUserMode::FlipQueue;
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorIntel, GpuArch::Intel, 3u, false, allCaps, forceFlip) == PacingMode::FlipQueue);
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, forceFlip) == PacingMode::FlipQueueNvMetered);
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, fmOff) == PacingMode::HostPresentWait);

		// 3. NvngxDx12: always Streamline regardless of vendor/arch/fg/userMode
		CHECK(SelectPacingMode(PacingRoute::NvngxDx12, kVendorAmd, GpuArch::Rdna4, 2u, false, allCaps, autoUser) == PacingMode::Streamline);
		CHECK(SelectPacingMode(PacingRoute::NvngxDx12, kVendorAmd, GpuArch::Rdna4, 3u, false, allCaps, autoUser) == PacingMode::Streamline);
		CHECK(SelectPacingMode(PacingRoute::NvngxDx12, kVendorAmd, GpuArch::Rdna4, 4u, false, allCaps, forceFlip) == PacingMode::Streamline);
		CHECK(SelectPacingMode(PacingRoute::NvngxDx12, kVendorAmd, GpuArch::Rdna3, 2u, false, allCaps, autoUser) == PacingMode::Streamline);
		CHECK(SelectPacingMode(PacingRoute::NvngxDx12, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, autoUser) == PacingMode::Streamline);

		// 4. Vulkan: NVIDIA with VK_NV_present_metering -> VkPresentMetering; otherwise CpuPacer (never XefgNative)
		CHECK(SelectPacingMode(PacingRoute::Vulkan, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, autoUser) == PacingMode::VkPresentMetering);
		CHECK(SelectPacingMode(PacingRoute::Vulkan, kVendorNvidia, GpuArch::Nvidia, 3u, false, noCaps, autoUser) == PacingMode::CpuPacer);
		UserSettings noVkMeter = autoUser;
		noVkMeter.disableVkPresentMetering = true;
		CHECK(SelectPacingMode(PacingRoute::Vulkan, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, noVkMeter) == PacingMode::CpuPacer);
		CHECK(SelectPacingMode(PacingRoute::Vulkan, kVendorAmd, GpuArch::Rdna4, 3u, false, allCaps, autoUser) == PacingMode::CpuPacer);

		// 5. User Xefg mode
		UserSettings xefgMode = autoUser;
		xefgMode.mode = PacingUserMode::Xefg;
		CHECK(SelectPacingMode(PacingRoute::XeFgHostDx12, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, xefgMode) == PacingMode::XefgNative);
		CHECK(SelectPacingMode(PacingRoute::Vulkan, kVendorNvidia, GpuArch::Nvidia, 3u, false, allCaps, xefgMode) == PacingMode::CpuPacer);

		// 6. v17r126: VulkanPolicy::ResolveCpuPacer (3 env modes x 2 hwPacing states)
		CHECK(!VulkanPolicy::ResolveCpuPacer(VulkanPolicy::PacingMode::Off, false));
		CHECK(!VulkanPolicy::ResolveCpuPacer(VulkanPolicy::PacingMode::Off, true));
		CHECK(VulkanPolicy::ResolveCpuPacer(VulkanPolicy::PacingMode::Auto, false));
		CHECK(!VulkanPolicy::ResolveCpuPacer(VulkanPolicy::PacingMode::Auto, true));
		CHECK(VulkanPolicy::ResolveCpuPacer(VulkanPolicy::PacingMode::Force, false));
		CHECK(!VulkanPolicy::ResolveCpuPacer(VulkanPolicy::PacingMode::Force, true));
	}


	// ---- v17r59b: DX12 XeFG output host route policy, transactional patcher & unlock bytes ----
	{
		using namespace XeFgHost;

		// 1. SelectHostRoute matrix
		{
			HostRouteInput in{};
			in.userMode = HostMode::Auto;
			in.vendorId = kVendorAmd;
			in.versionSupported = true;
			in.fgOutputIsXeFg = true;

			auto d = SelectHostRoute(in);
			CHECK(d.active && d.applyMfgPort && d.applyUnlock && std::string(d.reason) == "ok");

			// NVIDIA non-Intel
			in.vendorId = kVendorNvidia;
			d = SelectHostRoute(in);
			CHECK(d.active && d.applyMfgPort && d.applyUnlock && std::string(d.reason) == "ok");

			// Intel native: pass-through without MfgPort or unlock
			in.vendorId = kVendorIntel;
			d = SelectHostRoute(in);
			CHECK(d.active && !d.applyMfgPort && !d.applyUnlock && std::string(d.reason) == "intel_native");

			// Foreign mod yields
			in.vendorId = kVendorAmd;
			in.hasForeignMod = true;
			d = SelectHostRoute(in);
			CHECK(!d.active && !d.applyMfgPort && !d.applyUnlock && std::string(d.reason) == "foreign_mod");
			in.hasForeignMod = false;

			// Unsupported version: pass-through without MfgPort or unlock
			in.versionSupported = false;
			d = SelectHostRoute(in);
			CHECK(d.active && !d.applyMfgPort && !d.applyUnlock && std::string(d.reason) == "unsupported_version");
			in.versionSupported = true;

			// User Off vs Env override (env wins over menu)
			in.userMode = HostMode::Off;
			d = SelectHostRoute(in);
			CHECK(!d.active && std::string(d.reason) == "user_disabled");

			in.envForceOn = true;
			d = SelectHostRoute(in);
			CHECK(d.active && d.applyMfgPort && d.applyUnlock && std::string(d.reason) == "ok");

			in.envForceOff = true;
			d = SelectHostRoute(in);
			CHECK(!d.active && std::string(d.reason) == "env_disabled");
			in.envForceOff = false;
			in.envForceOn = false;
			in.userMode = HostMode::Auto;

			// Poisoned process permanently disables host route
			in.poisoned = true;
			d = SelectHostRoute(in);
			CHECK(!d.active && std::string(d.reason) == "poisoned");
			in.poisoned = false;

			// Not XeFG output
			in.fgOutputIsXeFg = false;
			d = SelectHostRoute(in);
			CHECK(!d.active && std::string(d.reason) == "not_host");
		}

		// 2. Pre-Init WMMA gate invariant (model 18 must NEVER enable WMMA / RS override)
		CHECK(ShouldEnableWmmaForHostModel(16, true, true));
		CHECK(!ShouldEnableWmmaForHostModel(18, true, true));
		CHECK(!ShouldEnableWmmaForHostModel(17, true, true));
		CHECK(!ShouldEnableWmmaForHostModel(16, false, true));
		CHECK(!ShouldEnableWmmaForHostModel(16, true, false));

		// 3. FindVendorGateSite: 1.3.1.78 exact match (0x20DA4F, disp 0xCC -> E9 CD 00 00 00 90)
		{
			std::vector<uint8_t> code(64, 0x90);
			// Place pattern at offset 16 so patchRva = sectionRva + 23 == 0x20DA4F
			const uint32_t sectionRva = 0x20DA4Fu - 23u;
			const uint8_t pat[22] = {
				0xE8, 0x11, 0x22, 0x33, 0x44,       // call is_intel
				0x84, 0xC0,                         // test al, al
				0x0F, 0x85, 0xCC, 0x00, 0x00, 0x00, // jne +0xCC (exit = +13 + 0xCC)
				0x83, 0xFB, 0x01,                   // cmp ebx, 1
				0x0F, 0x86, 0xC3, 0x00, 0x00, 0x00, // jbe +0xC3 (exit = +22 + 0xC3 == +13 + 0xCC)
			};
			std::memcpy(code.data() + 16, pat, sizeof(pat));
			const auto m = FindVendorGateSite(code, sectionRva);
			CHECK(m.found && !m.ambiguous);
			CHECK(m.patchRva == kRefVendorGate13178);
			CHECK(m.branchDisp == 0xCC);
			const std::array<uint8_t, 6> expOrig = { 0x0F, 0x85, 0xCC, 0x00, 0x00, 0x00 };
			const std::array<uint8_t, 6> expRepl = { 0xE9, 0xCD, 0x00, 0x00, 0x00, 0x90 };
			CHECK(m.original == expOrig);
			CHECK(m.replacement == expRepl);

			// Non-converging branch target must be rejected
			code[16 + 18] = 0xC4;
			const auto bad = FindVendorGateSite(code, sectionRva);
			CHECK(!bad.found && !bad.ambiguous);

			// Duplicate match must be flagged ambiguous
			code[16 + 18] = 0xC3;
			std::memcpy(code.data() + 40, pat, sizeof(pat));
			const auto dup = FindVendorGateSite(code, sectionRva);
			CHECK(!dup.found && dup.ambiguous);
		}

		// 4. BuildXeFgUnlockPatches: 1.3.1.78 (4x, no libxell) and 1.3.4.95 (6x, with libxell 0xD1C9), NEVER 0x1A5DE4
		{
			VendorGateMatch vg{};
			vg.found = true;
			vg.patchRva = kRefVendorGate13178;
			vg.original = { 0x0F, 0x85, 0xCC, 0x00, 0x00, 0x00 };
			vg.replacement = { 0xE9, 0xCD, 0x00, 0x00, 0x00, 0x90 };

			UnlockRvas rvas{ kRefOverrideClamp, kRefDefaultCeiling, kRefReportedMax, kRefLiveCountNoReinit, kRefLlGate };
			std::vector<Patch> fgPatches;
			std::vector<Patch> llPatches;

			// 1.3.1.78 at 4x (3 generated): 5 FG sites, 0 LL sites, 0x1A5DE4 absent
			CHECK(BuildXeFgUnlockPatches(3u, 0x16Cu, rvas, vg, true, fgPatches, llPatches));
			CHECK(fgPatches.size() == 5u);
			CHECK(llPatches.empty());
			for (const auto& patch : fgPatches)
				CHECK(patch.rva != kRefKeep2xModel);
			CHECK(fgPatches[0].rva == kRefVendorGate13178 && fgPatches[0].size == 6u);
			CHECK(fgPatches[1].rva == kRefDefaultCeiling && fgPatches[1].replacement[1] == 3u);
			CHECK(fgPatches[2].rva == kRefOverrideClamp && fgPatches[2].original[2] == 0x6Cu && fgPatches[2].replacement[6] == 3u);
			CHECK(fgPatches[3].rva == kRefReportedMax && fgPatches[3].replacement[1] == 3u);
			CHECK(fgPatches[4].rva == kRefLiveCountNoReinit && fgPatches[4].size == 10u && fgPatches[4].replacement[2] == 0x00u);

			// 1.3.4.95 at 6x (5 generated) with libxell gate: overrideCount = 0x18C, 1 LL patch
			CHECK(BuildXeFgUnlockPatches(5u, 0x18Cu, rvas, vg, true, fgPatches, llPatches));
			CHECK(fgPatches.size() == 5u);
			CHECK(llPatches.size() == 1u);
			CHECK(fgPatches[2].original[2] == 0x8Cu && fgPatches[2].original[3] == 0x01u && fgPatches[2].replacement[6] == 5u);
			CHECK(llPatches[0].rva == kRefLlGate && llPatches[0].original[2] == 3u && llPatches[0].replacement[2] == 5u);

			// Out-of-range generated count rejected
			CHECK(!BuildXeFgUnlockPatches(1u, 0x16Cu, rvas, vg, false, fgPatches, llPatches));
			CHECK(!BuildXeFgUnlockPatches(6u, 0x16Cu, rvas, vg, false, fgPatches, llPatches));
		}

		// 5. Transactional patcher: Preflight reject, mid-write Rollback, rollback-fail Poisoned, and reverse Restore
		{
			struct MockBackend
			{
				std::array<uint8_t, 64> mem{};
				int failPreflightAt = -1;
				int failWriteAt = -1;
				int failRestoreAt = -1;
				int writeCalls = 0;
				int preflightCalls = 0;
				std::vector<uint32_t> restoreOrder;

				bool Preflight(Patch& p) noexcept
				{
					const int idx = preflightCalls++;
					if (idx == failPreflightAt)
						return false;
					return std::memcmp(mem.data() + p.rva, p.original.data(), p.size) == 0;
				}
				bool Write(const Patch& p, bool restore) noexcept
				{
					const int idx = writeCalls++;
					if (restore)
					{
						restoreOrder.push_back(p.rva);
						if (failRestoreAt >= 0 && static_cast<int>(restoreOrder.size()) - 1 == failRestoreAt)
							return false;
						std::memcpy(mem.data() + p.rva, p.original.data(), p.size);
						return true;
					}
					if (idx == failWriteAt)
					{
						// Simulate partial write before failing verification
						mem[p.rva] = p.replacement[0];
						return false;
					}
					std::memcpy(mem.data() + p.rva, p.replacement.data(), p.size);
					return true;
				}
			};

			auto make3Patches = []() {
				std::vector<Patch> v(3);
				v[0] = { 0u, 4u, { 1, 2, 3, 4 }, { 11, 12, 13, 14 }, 0, "p0" };
				v[1] = { 8u, 4u, { 5, 6, 7, 8 }, { 15, 16, 17, 18 }, 0, "p1" };
				v[2] = { 16u, 4u, { 9, 10, 11, 12 }, { 19, 20, 21, 22 }, 0, "p2" };
				return v;
			};

			// Preflight rejection: zero writes occur
			{
				MockBackend b{};
				auto patches = make3Patches();
				for (const auto& pt : patches)
					std::memcpy(b.mem.data() + pt.rva, pt.original.data(), pt.size);
				b.failPreflightAt = 2;
				CHECK(InstallPatches(std::span<Patch>(patches), b) == PatchResult::Rejected);
				CHECK(b.writeCalls == 0);
			}

			// Write failure at index 2: rolls back 2, 1, 0 in reverse order and restores original memory
			{
				MockBackend b{};
				auto patches = make3Patches();
				for (const auto& pt : patches)
					std::memcpy(b.mem.data() + pt.rva, pt.original.data(), pt.size);
				const auto snapshot = b.mem;
				b.failWriteAt = 2;
				CHECK(InstallPatches(std::span<Patch>(patches), b) == PatchResult::RolledBack);
				CHECK(b.mem == snapshot);
				CHECK(b.restoreOrder.size() == 3u && b.restoreOrder[0] == 16u && b.restoreOrder[1] == 8u && b.restoreOrder[2] == 0u);
			}

			// Rollback failure: returns Poisoned
			{
				MockBackend b{};
				auto patches = make3Patches();
				for (const auto& pt : patches)
					std::memcpy(b.mem.data() + pt.rva, pt.original.data(), pt.size);
				b.failWriteAt = 2;
				b.failRestoreAt = 1;
				CHECK(InstallPatches(std::span<Patch>(patches), b) == PatchResult::Poisoned);
			}

			// Happy path + reverse RestorePatches
			{
				MockBackend b{};
				auto patches = make3Patches();
				for (const auto& pt : patches)
					std::memcpy(b.mem.data() + pt.rva, pt.original.data(), pt.size);
				const auto snapshot = b.mem;
				CHECK(InstallPatches(std::span<Patch>(patches), b) == PatchResult::Success);
				CHECK(b.mem[0] == 11 && b.mem[8] == 15 && b.mem[16] == 19);
				CHECK(RestorePatches(std::span<const Patch>(patches), b));
				CHECK(b.mem == snapshot);
				CHECK(b.restoreOrder.size() == 3u && b.restoreOrder[0] == 16u && b.restoreOrder[1] == 8u && b.restoreOrder[2] == 0u);
			}
		}
	}

	// v17r59c-2: HostPresentWaitPolicy (layout lookup, 16-byte abs jmp, HostWaitScheduler, TimestampDeadline, OutputIntervalStats)
	{
		using namespace Pacing;

		// Layout lookup: pinned 1.3.1.78 succeeds, unknown timestamp/size returns nullptr
		const auto* lay78 = FindHostPresentWaitLayout(0x69CB0F4Du, 0x015ED000u);
		CHECK(lay78 != nullptr);
		if (lay78)
		{
			CHECK(lay78->presentThunkRva == 0x25C0u);
			CHECK(lay78->schedThunkRva == 0x3100u);
			CHECK(lay78->timestampThunkRva == 0x3430u);
			CHECK(lay78->presentThunkExpected[0] == 0xE9u);
			CHECK(lay78->schedThunkExpected[0] == 0xE9u);
			CHECK(lay78->timestampThunkExpected[0] == 0xE9u);
		}
		CHECK(FindHostPresentWaitLayout(0x12345678u, 0x015ED000u) == nullptr);
		CHECK(FindHostPresentWaitLayout(0x69CB0F4Du, 0x01000000u) == nullptr);

		// 1.3.4.95 lookup; size and timestamp of the two builds never mix
		const auto* lay95 = FindHostPresentWaitLayout(0x6A95ED0Fu, 0x015D7000u);
		CHECK(lay95 != nullptr && lay95 != lay78);
		CHECK(FindHostPresentWaitLayout(0x6A95ED0Fu, 0x015ED000u) == nullptr);
		CHECK(FindHostPresentWaitLayout(0x69CB0F4Du, 0x015D7000u) == nullptr);

		// Every pinned thunk is E9 rel32 + 11 x CC and lands on its native function
		for (const auto* lay : { lay78, lay95 })
		{
			if (!lay)
				continue;
			const std::array<std::pair<uint32_t, const std::array<uint8_t, 16>*>, 3> thunks = { {
				{ lay->presentThunkRva, &lay->presentThunkExpected },
				{ lay->schedThunkRva, &lay->schedThunkExpected },
				{ lay->timestampThunkRva, &lay->timestampThunkExpected },
			} };
			const std::array<uint32_t, 3> natives = { lay->nativePresentRva, lay->schedFnRva, lay->timestampFnRva };
			for (size_t i = 0; i < thunks.size(); ++i)
			{
				const auto& bytes = *thunks[i].second;
				int32_t rel = 0;
				std::memcpy(&rel, bytes.data() + 1, sizeof(rel));
				CHECK(bytes[0] == 0xE9u);
				CHECK(static_cast<uint32_t>(static_cast<int64_t>(thunks[i].first) + 5 + rel) == natives[i]);
				bool pad = true;
				for (size_t b = 5; b < 16; ++b)
					pad = pad && bytes[b] == 0xCCu;
				CHECK(pad);
			}
			CHECK(lay->pacedCallerRva > lay->nativePresentRva && lay->lastFrameCallerRva > lay->pacedCallerRva);
		}
		if (lay95)
		{
			CHECK(lay95->presentThunkRva == 0x2600u && lay95->nativePresentRva == 0x21CA50u);
			CHECK(lay95->pacedCallerRva == 0x21D616u && lay95->lastFrameCallerRva == 0x21D798u);
			CHECK(lay95->ringSnapshotFnRva == 0x222040u);
			CHECK(lay95->limiterEnabledOffset == 0x340u && lay95->schedEnableOffset == 0x341u);
			CHECK(lay95->ringOffset == 0x168u && lay95->ringMeasuredOffset == 0x1B8u);
			CHECK(lay95->burstLimiterField == 0x28u && lay95->burstGateOffset == 0xC0u);
		}

		// BuildAbsoluteJump16 encoding: FF 25 00 00 00 00 <addr64> CC CC
		{
			const uintptr_t target = static_cast<uintptr_t>(0x00007FF612345678ULL);
			const auto jmp = BuildAbsoluteJump16(target);
			CHECK(jmp[0] == 0xFFu && jmp[1] == 0x25u && jmp[2] == 0x00u && jmp[3] == 0x00u && jmp[4] == 0x00u && jmp[5] == 0x00u);
			uint64_t decoded = 0;
			std::memcpy(&decoded, jmp.data() + 6, sizeof(decoded));
			CHECK(decoded == static_cast<uint64_t>(target));
			CHECK(jmp[14] == 0xCCu && jmp[15] == 0xCCu);
		}

		// HostWaitScheduler: 2x passthrough (count=1 -> multiplier=2)
		{
			HostWaitScheduler sched;
			const auto p1 = sched.PlanWait(1, 1, 10000000LL, false);
			const auto p2 = sched.PlanWait(1, 1, 25000000LL, false);
			CHECK(!p1.active && p1.waitNs == 0);
			CHECK(!p2.active && p2.waitNs == 0);
		}

		// HostWaitScheduler: 3x (count=2) steady 15 ms bursts -> 5 ms step, re-anchored each burst
		{
			HostWaitScheduler sched;
			// Prime burst 0 at t=100ms, burst 1 at t=115ms -> median period = 15ms, step = 5ms
			const auto prime = sched.PlanWait(1, 2, 100000000LL, false);
			CHECK(!prime.active);
			const auto b1f1 = sched.PlanWait(1, 2, 115000000LL, false);
			CHECK(b1f1.active && !b1f1.late);
			CHECK(b1f1.periodNs == 15000000LL);
			CHECK(b1f1.stepNs == 5000000LL);
			CHECK(b1f1.waitNs == 5000000LL);
			// Frame 2 arrives 5ms later at t=120ms -> target = 125ms -> wait 5ms
			const auto b1f2 = sched.PlanWait(2, 2, 120000000LL, false);
			CHECK(b1f2.active && !b1f2.late && b1f2.waitNs == 5000000LL);
		}

		// HostWaitScheduler: late frames do not carry debt to next burst & catch-up capped at 3 slots
		{
			HostWaitScheduler sched;
			sched.PlanWait(1, 4, 100000000LL, false); // 5x (count=4)
			sched.PlanWait(1, 4, 120000000LL, false); // period=20ms, step=4ms, target=124ms
			// Simulate 4 late frames arriving far past target (t=150ms)
			const auto l1 = sched.PlanWait(2, 4, 150000000LL, false);
			const auto l2 = sched.PlanWait(3, 4, 150000000LL, false);
			const auto l3 = sched.PlanWait(4, 4, 150000000LL, false);
			CHECK(l1.late && l1.waitNs == 0);
			CHECK(l2.late && l2.waitNs == 0);
			CHECK(l3.late && l3.waitNs == 0);
			CHECK(sched.BurstCatchupCount() <= HostWaitScheduler::kMaxCatchupSlots);
			// Next burst at t=160ms re-anchors cleanly without carrying timing debt
			const auto nextBurst = sched.PlanWait(1, 4, 160000000LL, false);
			CHECK(nextBurst.active && !nextBurst.late);
			CHECK(nextBurst.waitNs == nextBurst.stepNs);
		}

		// HostWaitScheduler: NVIDIA flip metering skips waits for index > 1
		{
			HostWaitScheduler sched;
			sched.PlanWait(1, 2, 100000000LL, true);
			const auto f1 = sched.PlanWait(1, 2, 115000000LL, true);
			const auto f2 = sched.PlanWait(2, 2, 115500000LL, true);
			CHECK(f1.active && !f1.meteredSkip && f1.waitNs == 5000000LL);
			CHECK(f2.active && f2.meteredSkip && f2.waitNs == 0);
		}

		// HoldBack: a made-up XeFG that makes the next frames only after the last one before was shown. own: ms the game needs for a picture,
		// first: for the first frame. Even pacing alone slows the game down to first x multiplier
		{
			const auto run = [](double own, double first, uint32_t multiplier, bool yields, double& worstGap) {
				HoldBack hold;
				double opens = 0.0, share = 1.0, sum = 0.0;
				std::array<double, 15> last{};
				last.fill(own);
				worstGap = 0.0;
				for (int i = 0; i < 3000; ++i)
				{
					auto sorted = last;
					std::sort(sorted.begin(), sorted.end());
					const double step = sorted[7] / multiplier * share, shown = opens + first + step * (multiplier - 1u), ready = opens + own;
					if (yields)
					{
						hold.Next(ready <= shown);
						share = hold.Share();
					}
					const double next = std::max(ready, shown), period = next - opens;
					last[static_cast<size_t>(i) % last.size()] = period;
					if (i >= 2000)
					{
						sum += period / 1000.0;
						worstGap = std::max(worstGap, next + first - shown);
					}
					opens = next;
				}
				return sum;
			};
			double gap = 0.0;
			const double slow = run(16.7, 6.0, 4u, false, gap), free = run(16.7, 6.0, 4u, true, gap);
			CHECK(slow > 23.9 && slow < 24.1);                 // 60 pictures a second became 42
			CHECK(free < 16.7 * 1.02 && gap < 6.5);
			CHECK(run(16.7, 3.0, 4u, true, gap) < 16.71 && gap < 4.5); // room enough: it stays even
			CHECK(run(16.7, 6.0, 6u, false, gap) > 35.9 && run(16.7, 6.0, 6u, true, gap) < 16.7 * 1.03);
			HoldBack h;
			for (int i = 0; i < 100; ++i) h.Next(true);
			CHECK(h.Share() == 0.5);
			for (int i = 0; i < 300; ++i) h.Next(false);
			CHECK(h.Share() == 1.0);
			// The scheduler's steps with a share, where nothing else changes
			HostWaitScheduler sched;
			sched.SetShare(0.8);
			sched.PlanWait(1, 2, 100000000LL, false);
			const auto f = sched.PlanWait(1, 2, 115000000LL, false);
			CHECK(f.active && f.periodNs == 15000000LL && f.stepNs == 4000000LL && f.waitNs == 4000000LL);
			HostWaitScheduler stamps;
			stamps.SetShare(0.8);
			// XeFG's own deadline has the even step in it: 5 ms for the first frame of 15 ms at 3x
			CHECK(stamps.ComputeTimestampDeadline(5000000LL, 15000000LL, 0.0f, 1u, 3u) == 4000000LL);
			CHECK(stamps.ComputeTimestampDeadline(10000000LL, 15000000LL, 0.0f, 2u, 3u) == 8000000LL);
		}

		// ComputeTimestampDeadline: 3x..6x restores median step when native ring clamp is smaller; 2x unchanged
		{
			HostWaitScheduler sched;
			// 2x (countPlus1=2): unchanged
			CHECK(sched.ComputeTimestampDeadline(100000000LL, 15000000LL, 10.0f, 1u, 2u) == 100000000LL);
			// 3x (countPlus1=3): median=15ms (unit=5ms), ring=9ms (clampedUnit=3ms) -> shift = +2ms on index 1
			const int64_t ts1 = sched.ComputeTimestampDeadline(100000000LL, 15000000LL, 9.0f, 1u, 3u);
			CHECK(ts1 == 102000000LL);
			// Index 2 in same burst adds fixed burstStep (5ms)
			const int64_t ts2 = sched.ComputeTimestampDeadline(103000000LL, 15000000LL, 9.0f, 2u, 3u);
			CHECK(ts2 == 107000000LL);
			// 6x (countPlus1=6): median=18ms (unit=3ms), ring=12ms (clampedUnit=2ms) -> shift = +1ms on index 1
			const int64_t ts6 = sched.ComputeTimestampDeadline(200000000LL, 18000000LL, 12.0f, 1u, 6u);
			CHECK(ts6 == 201000000LL);
		}

		// ComputeOutputIntervalStats: steady 5ms intervals -> p50=p95=p99=5.0, stdDev=0.0
		{
			std::array<int64_t, 11> ts{};
			for (size_t i = 0; i < ts.size(); ++i)
				ts[i] = static_cast<int64_t>(i) * 5000000LL;
			const auto st = ComputeOutputIntervalStats(ts.data(), ts.size());
			CHECK(st.count == 10u);
			CHECK(std::fabs(st.p50Ms - 5.0) < 1e-6);
			CHECK(std::fabs(st.p95Ms - 5.0) < 1e-6);
			CHECK(std::fabs(st.p99Ms - 5.0) < 1e-6);
			CHECK(st.stdDevMs < 1e-6);
		}
	}

	// v17r58w: WMMA partial-tile ceil dispatch (StockBounds b1) & Init grid-limit guard
	{
		// Exact 5 odd shapes seen on 1440p RDNA 3 Hell is Us (layers 7, 8, 11, 13, 14):
		// Layer 7: 640x360 (stock 80x45, intel 8x8), tile 16x16 -> ceil 40x23
		{
			const auto strict = VulkanPolicy::ComputeWmmaDispatchGrid(80u, 45u, 8u, 8u, 16u, 16u, false);
			CHECK(!strict.ok);
			const auto partial = VulkanPolicy::ComputeWmmaDispatchGrid(80u, 45u, 8u, 8u, 16u, 16u, true);
			CHECK(partial.ok);
			CHECK(partial.gx == 40u && partial.gy == 23u);
			CHECK(partial.stockW == 640u && partial.stockH == 360u);
		}
		// Layer 8: 320x184 (stock 40x23, intel 8x8), tile 16x16 -> ceil 20x12
		{
			const auto strict = VulkanPolicy::ComputeWmmaDispatchGrid(40u, 23u, 8u, 8u, 16u, 16u, false);
			CHECK(!strict.ok);
			const auto partial = VulkanPolicy::ComputeWmmaDispatchGrid(40u, 23u, 8u, 8u, 16u, 16u, true);
			CHECK(partial.ok);
			CHECK(partial.gx == 20u && partial.gy == 12u);
			CHECK(partial.stockW == 320u && partial.stockH == 184u);
		}
		// Layer 11: 320x184 (stock 10x23, intel 32x8), tile 16x16 -> ceil 20x12
		{
			const auto strict = VulkanPolicy::ComputeWmmaDispatchGrid(10u, 23u, 32u, 8u, 16u, 16u, false);
			CHECK(!strict.ok);
			const auto partial = VulkanPolicy::ComputeWmmaDispatchGrid(10u, 23u, 32u, 8u, 16u, 16u, true);
			CHECK(partial.ok);
			CHECK(partial.gx == 20u && partial.gy == 12u);
			CHECK(partial.stockW == 320u && partial.stockH == 184u);
		}
		// Layers 13 & 14 (3459485/3452733): 1440p 40x24 (stock 5x3, intel 8x8), tile 16x8 -> ceil 3x3
		{
			const auto strict = VulkanPolicy::ComputeWmmaDispatchGrid(5u, 3u, 8u, 8u, 16u, 8u, false);
			CHECK(!strict.ok);
			const auto partial = VulkanPolicy::ComputeWmmaDispatchGrid(5u, 3u, 8u, 8u, 16u, 8u, true);
			CHECK(partial.ok);
			CHECK(partial.gx == 3u && partial.gy == 3u);
			CHECK(partial.stockW == 40u && partial.stockH == 24u);
		}
		// v17r63: Layers 13 & 14 at 1080p (stock 4x3, intel 8x8 -> 32x24, tile 16x8 -> 2x3 exact in both modes)
		// and Flow 34517926/3453044 at 1080p (stock 15x9, intel 8x8 -> 120x72, tile 16x8 -> strict reject, partial 8x9)
		{
			const auto exact1080 = VulkanPolicy::ComputeWmmaDispatchGrid(4u, 3u, 8u, 8u, 16u, 8u, false);
			CHECK(exact1080.ok && exact1080.gx == 2u && exact1080.gy == 3u);
			CHECK(exact1080.stockW == 32u && exact1080.stockH == 24u);
			const auto flowStrict = VulkanPolicy::ComputeWmmaDispatchGrid(15u, 9u, 8u, 8u, 16u, 8u, false);
			CHECK(!flowStrict.ok);
			const auto flowPartial = VulkanPolicy::ComputeWmmaDispatchGrid(15u, 9u, 8u, 8u, 16u, 8u, true);
			CHECK(flowPartial.ok && flowPartial.gx == 8u && flowPartial.gy == 9u);
			CHECK(flowPartial.stockW == 120u && flowPartial.stockH == 72u);
		}
		// 1080p half-res (960x540 -> layer 7 480x272 or 480x270) & 4K half-res (1920x1080 -> 960x544 or 960x540)
		{
			const auto g1080 = VulkanPolicy::ComputeWmmaDispatchGrid(60u, 34u, 8u, 8u, 16u, 16u, true); // 480x272
			CHECK(g1080.ok && g1080.gx == 30u && g1080.gy == 17u);
			const auto g4k = VulkanPolicy::ComputeWmmaDispatchGrid(120u, 68u, 8u, 8u, 16u, 16u, true); // 960x544
			CHECK(g4k.ok && g4k.gx == 60u && g4k.gy == 34u);
			// Divisible shape works in both strict and partial modes
			const auto even = VulkanPolicy::ComputeWmmaDispatchGrid(80u, 46u, 16u, 16u, 8u, 16u, false);
			CHECK(even.ok && even.gx == 160u && even.gy == 46u);
			// Zero & 65535 overflow rejected
			CHECK(!VulkanPolicy::ComputeWmmaDispatchGrid(0u, 10u, 8u, 8u, 16u, 16u, true).ok);
			CHECK(!VulkanPolicy::ComputeWmmaDispatchGrid(65536u, 1u, 16u, 16u, 16u, 16u, true).ok);
		}
		// DxbcRootSignatureParamCount: RTS0 part found among other parts; old 4-param shaders are told apart
		{
			auto put32 = [](std::vector<uint8_t>& b, size_t off, uint32_t v) {
				for (int k = 0; k < 4; ++k)
					b[off + k] = static_cast<uint8_t>((v >> (8 * k)) & 0xFFu);
			};
			auto makeDxbc = [&](bool withRts0, uint32_t numParams) {
				// header 32 + 2 offsets, part A ("DXIL", 4 bytes data), part B ("RTS0", 24 bytes data)
				std::vector<uint8_t> b(40 + 12 + 32, 0);
				b[0] = 'D'; b[1] = 'X'; b[2] = 'B'; b[3] = 'C';
				put32(b, 28, 2u);
				put32(b, 32, 40u);
				put32(b, 36, 52u);
				put32(b, 40, 0x4C495844u); // DXIL
				put32(b, 44, 4u);
				put32(b, 52, withRts0 ? 0x30535452u : 0x4E475349u); // RTS0 or ISGN
				put32(b, 56, 24u);
				put32(b, 60, 2u);          // RS version 1.1
				put32(b, 64, numParams);
				return b;
			};
			const auto rs5 = makeDxbc(true, 5u);
			const auto rs4 = makeDxbc(true, 4u);
			const auto noRs = makeDxbc(false, 5u);
			CHECK(VulkanPolicy::DxbcRootSignatureParamCount(rs5.data(), rs5.size()) == 5);
			CHECK(VulkanPolicy::DxbcRootSignatureParamCount(rs4.data(), rs4.size()) == 4);
			CHECK(VulkanPolicy::DxbcRootSignatureParamCount(noRs.data(), noRs.size()) == -1);
			CHECK(VulkanPolicy::DxbcRootSignatureParamCount(rs5.data(), 60u) == -1);   // truncated RTS0
			CHECK(VulkanPolicy::DxbcRootSignatureParamCount(nullptr, 0u) == -1);
			auto bad = rs5;
			bad[0] = 'X';
			CHECK(VulkanPolicy::DxbcRootSignatureParamCount(bad.data(), bad.size()) == -1);
			auto wildOffset = rs5;
			put32(wildOffset, 36, 0xFFFFFFF0u);
			CHECK(VulkanPolicy::DxbcRootSignatureParamCount(wildOffset.data(), wildOffset.size()) == -1);
		}

		// WmmaLayerFitsGridLimit: standard resolutions pass, degenerate or >65535 groups fail
		{
			CHECK(VulkanPolicy::WmmaLayerFitsGridLimit(1920u, 1080u, 8u, 4u));
			CHECK(VulkanPolicy::WmmaLayerFitsGridLimit(2560u, 1440u, 8u, 4u));
			CHECK(VulkanPolicy::WmmaLayerFitsGridLimit(3840u, 2160u, 8u, 4u));
			CHECK(!VulkanPolicy::WmmaLayerFitsGridLimit(0u, 1440u, 8u, 4u));
			CHECK(!VulkanPolicy::WmmaLayerFitsGridLimit(1920u, 262145u, 8u, 4u)); // ceil(262145/4)=65537 > 65535
		}
	}

	// v17r59d: DX12 host route Init model selection (by maxInterpolatedFrames) & ExecuteGuard dispatch policy
	{
		using namespace XeFgHost;

		// CUDA host model gate mirrors WMMA gate: only model 16 enables CUDA
		CHECK(ShouldEnableCudaForHostModel(16, true, true));
		CHECK(!ShouldEnableCudaForHostModel(18, true, true));
		CHECK(!ShouldEnableCudaForHostModel(17, true, true));
		CHECK(!ShouldEnableCudaForHostModel(16, false, true));
		CHECK(!ShouldEnableCudaForHostModel(16, true, false));

		// 2x init (maxInterpolatedFrames == 1): MUST select DP4a model 18 with CUDA/WMMA OFF (rs_override=0)
		{
			HostInitModelInput in{};
			in.hostAttached = true;
			in.mfgPortInstalled = true;
			in.unlockSucceeded = true;
			in.unlockedMax = 5u;
			in.requestedMaxInterpolated = 1u;
			in.effectivePath = HostPathPreference::Wmma;
			in.wmmaReady = true;
			in.cudaReady = true;
			const auto d = SelectHostInitModel(in);
			CHECK(d.model == 18);
			CHECK(!d.overrideToDp4a);
			CHECK(d.overrideModel == 0);
			CHECK(!d.useCuda);
			CHECK(!d.useWmma);
			CHECK(d.effectiveMaxInterpolated == 1u);
		}

		// What Init asked for is told to XeFG again where the unlock put the largest number in its place
		CHECK(CountAfterInit(1u, true, 5u, false) == 1u);
		CHECK(CountAfterInit(0u, true, 5u, false) == 1u);
		CHECK(CountAfterInit(3u, true, 5u, false) == 3u);
		CHECK(CountAfterInit(5u, true, 5u, false) == 0u);
		CHECK(CountAfterInit(9u, true, 5u, false) == 0u);
		CHECK(CountAfterInit(kUseMaxSupportedInterpolatedFrames, true, 5u, false) == 0u);
		CHECK(CountAfterInit(1u, false, 5u, false) == 0u);
		CHECK(CountAfterInit(1u, true, 5u, true) == 0u);

		// 0xFFFFFFFF (USE_MAX_SUPPORTED) with unlock succeeded -> model 16 + CUDA/WMMA enabled per path, overrideModel=16
		{
			HostInitModelInput in{};
			in.hostAttached = true;
			in.mfgPortInstalled = true;
			in.unlockSucceeded = true;
			in.unlockedMax = 5u;
			in.requestedMaxInterpolated = kUseMaxSupportedInterpolatedFrames;
			in.effectivePath = HostPathPreference::Cuda;
			in.cudaReady = true;
			const auto dCuda = SelectHostInitModel(in);
			CHECK(dCuda.model == 16);
			CHECK(!dCuda.overrideToDp4a);
			CHECK(dCuda.overrideModel == 16);
			CHECK(dCuda.useCuda);
			CHECK(!dCuda.useWmma);
			CHECK(dCuda.effectiveMaxInterpolated == 5u);

			in.effectivePath = HostPathPreference::Wmma;
			in.cudaReady = false;
			in.wmmaReady = true;
			const auto dWmma = SelectHostInitModel(in);
			CHECK(dWmma.model == 16);
			CHECK(dWmma.overrideModel == 16);
			CHECK(!dWmma.useCuda);
			CHECK(dWmma.useWmma);
			CHECK(dWmma.effectiveMaxInterpolated == 5u);

			in.effectivePath = HostPathPreference::XmxPort;
			const auto dDxil = SelectHostInitModel(in);
			CHECK(dDxil.model == 16);
			CHECK(dDxil.overrideModel == 16);
			CHECK(std::string_view(dDxil.reason) == "mfg16_dxil");
			CHECK(!dDxil.useCuda);
			CHECK(!dDxil.useWmma);
		}

		// 0xFFFFFFFF when unlock failed -> clamped to 1 (2x), so model 18 with CUDA/WMMA OFF
		{
			HostInitModelInput in{};
			in.hostAttached = true;
			in.mfgPortInstalled = true;
			in.unlockSucceeded = false;
			in.unlockedMax = 0u;
			in.requestedMaxInterpolated = kUseMaxSupportedInterpolatedFrames;
			in.effectivePath = HostPathPreference::Cuda;
			in.cudaReady = true;
			const auto d = SelectHostInitModel(in);
			CHECK(d.model == 18);
			CHECK(d.overrideModel == 0);
			CHECK(!d.useCuda);
			CHECK(!d.useWmma);
			CHECK(d.effectiveMaxInterpolated == 1u);
		}

		// User explicitly picks Fallback (DP4a) on 3x+ -> model 18 with overrideToDp4a=true, overrideModel=18 (v17r65: same as the nvngx Fallback), CUDA/WMMA OFF
		{
			HostInitModelInput in{};
			in.hostAttached = true;
			in.mfgPortInstalled = true;
			in.unlockSucceeded = true;
			in.unlockedMax = 3u;
			in.requestedMaxInterpolated = 3u;
			in.effectivePath = HostPathPreference::Fallback;
			in.cudaReady = true;
			in.wmmaReady = true;
			const auto d = SelectHostInitModel(in);
			CHECK(d.model == 18);
			CHECK(d.overrideToDp4a);
			CHECK(d.overrideModel == 18);
			CHECK(!d.useCuda);
			CHECK(!d.useWmma);
			CHECK(d.effectiveMaxInterpolated == 3u);
		}

		// Intel native -> model 17, overrideModel=0 (clear), CUDA/WMMA OFF
		{
			HostInitModelInput in{};
			in.intelNative = true;
			in.requestedMaxInterpolated = kUseMaxSupportedInterpolatedFrames;
			in.cudaReady = true;
			in.wmmaReady = true;
			const auto d = SelectHostInitModel(in);
			CHECK(d.model == 17);
			CHECK(!d.overrideToDp4a);
			CHECK(d.overrideModel == 0);
			CHECK(!d.useCuda);
			CHECK(!d.useWmma);
		}

		// ExecuteGuard host dispatch policy: CUDA, WMMA D3D12, ShareFlows (PerBatch & PerFrame), and pass-through
		{
			HostExecuteInput in{};
			in.hostAttached = true;
			in.model = 16;
			in.cudaEnabled = true;
			in.numInterpolatedFrames = 3u;
			in.firstFrameIndex = 0u;
			in.paramFrameCount = 0u; // PerBatch (all 3 frames)
			const auto aCuda = SelectHostExecuteAction(in);
			CHECK(aCuda.kind == HostExecuteKind::AdoptCuda);
			CHECK(aCuda.perBatch);
			CHECK(aCuda.frameIndex == 1u);
			CHECK(aCuda.frameCount == 3u);

			in.cudaEnabled = false;
			in.wmmaEnabled = true;
			in.wmmaUsesD3D12Override = true;
			const auto aWmma = SelectHostExecuteAction(in);
			CHECK(aWmma.kind == HostExecuteKind::WmmaD3D12);

			// RDNA3 without native D3D12 WMMA override -> pass-through DXIL (no BeginDot4)
			in.wmmaUsesD3D12Override = false;
			CHECK(SelectHostExecuteAction(in).kind == HostExecuteKind::None);

			// Model 18 + ShareFlows ON + PerBatch (frameCount==0, 3 generated frames)
			in.model = 18;
			in.wmmaEnabled = false;
			in.shareFlowsEnabled = true;
			in.numInterpolatedFrames = 3u;
			in.firstFrameIndex = 0u;
			in.paramFrameCount = 0u;
			const auto aSfBatch = SelectHostExecuteAction(in);
			CHECK(aSfBatch.kind == HostExecuteKind::ShareFlows);
			CHECK(aSfBatch.perBatch);
			CHECK(aSfBatch.frameIndex == 1u);
			CHECK(aSfBatch.frameCount == 3u);

			// Model 18 + ShareFlows ON + PerFrame (frameCount==1, firstFrameIndex==1 -> 1-based frameIndex 2)
			in.firstFrameIndex = 1u;
			in.paramFrameCount = 1u;
			const auto aSfFrame = SelectHostExecuteAction(in);
			CHECK(aSfFrame.kind == HostExecuteKind::ShareFlows);
			CHECK(!aSfFrame.perBatch);
			CHECK(aSfFrame.frameIndex == 2u);
			CHECK(aSfFrame.frameCount == 3u);

			// 2x (numInterpolatedFrames==1) or ShareFlows OFF or yielded or Intel model 17 -> None
			in.numInterpolatedFrames = 1u;
			in.firstFrameIndex = 0u;
			in.paramFrameCount = 0u;
			CHECK(SelectHostExecuteAction(in).kind == HostExecuteKind::None);

			in.numInterpolatedFrames = 3u;
			in.shareFlowsEnabled = false;
			CHECK(SelectHostExecuteAction(in).kind == HostExecuteKind::None);

			in.shareFlowsEnabled = true;
			in.yielded = true;
			CHECK(SelectHostExecuteAction(in).kind == HostExecuteKind::None);

			in.yielded = false;
			in.model = 17;
			CHECK(SelectHostExecuteAction(in).kind == HostExecuteKind::None);
		}
	}

	// v17r59e: CompareBuildStamp (match, mismatch, empty, local)
	{
		using PluginDiagnostics::BuildStampState;
		using PluginDiagnostics::CompareBuildStamp;

		const auto match = CompareBuildStamp("b998d17a1234", "b998d17a1234\r\n");
		CHECK(match.state == BuildStampState::Match);
		CHECK(match.dllId == "b998d17a1234");
		CHECK(match.programsId == "b998d17a1234");

		const auto mismatch = CompareBuildStamp("b998d17a1234", " ef32ae0f5678 \n");
		CHECK(mismatch.state == BuildStampState::Mismatch);
		CHECK(mismatch.dllId == "b998d17a1234");
		CHECK(mismatch.programsId == "ef32ae0f5678");

		const auto emptyFile = CompareBuildStamp("b998d17a1234", "  \r\n");
		CHECK(emptyFile.state == BuildStampState::Unknown);

		const auto localDll = CompareBuildStamp("local", "b998d17a1234");
		CHECK(localDll.state == BuildStampState::Unknown);
	}

	// v17r59e: StuckWatch (menu low presents, 3-window stuck, recovery, FG disabled)
	{
		using Pacing::StuckWatch;
		using Pacing::StuckWatchEvent;

		StuckWatch w{};
		// Low presents (menu/pause) should never trigger stuck
		for (int i = 0; i < 5; ++i)
			CHECK(w.Feed(true, 2u, 20u, 0u) == StuckWatchEvent::None);

		// 3 consecutive windows with >= 60 presents and 0 executes -> Stuck on 3rd, silent on 4th
		CHECK(w.Feed(true, 2u, 60u, 0u) == StuckWatchEvent::None);
		CHECK(w.Feed(true, 2u, 75u, 0u) == StuckWatchEvent::None);
		CHECK(w.Feed(true, 2u, 60u, 0u) == StuckWatchEvent::Stuck);
		CHECK(w.Feed(true, 2u, 80u, 0u) == StuckWatchEvent::None);

		// Execute resumes -> Recovered, and can alert again if it gets stuck later
		CHECK(w.Feed(true, 2u, 90u, 3u) == StuckWatchEvent::Recovered);
		CHECK(w.Feed(true, 2u, 90u, 5u) == StuckWatchEvent::None);
		CHECK(w.Feed(true, 2u, 65u, 0u) == StuckWatchEvent::None);
		CHECK(w.Feed(true, 2u, 65u, 0u) == StuckWatchEvent::None);
		CHECK(w.Feed(true, 2u, 65u, 0u) == StuckWatchEvent::Stuck);

		// FG disabled or numInterpolated == 0 resets state cleanly without Recovered
		CHECK(w.Feed(false, 2u, 100u, 0u) == StuckWatchEvent::None);
		CHECK(w.Feed(true, 2u, 100u, 1u) == StuckWatchEvent::None);
		CHECK(w.Feed(true, 0u, 100u, 0u) == StuckWatchEvent::None);
	}

	// v17r60: Linux/RADV coopmat tuning flag, WG_SWIZZLE, Flow tile_h selection, TOPS, and 1-in-300/10s CoopLayerUsWindow
	{
		using namespace VulkanPolicy;

		// ResolveCoopMatTune: default OFF, ini enables, env overrides both ways
		CHECK(!ResolveCoopMatTune(L"", false));
		CHECK(ResolveCoopMatTune(L"", true));
		CHECK(ResolveCoopMatTune(L"1", false));
		CHECK(ResolveCoopMatTune(L"true", false));
		CHECK(ResolveCoopMatTune(L"on", false));
		CHECK(!ResolveCoopMatTune(L"0", true));
		CHECK(!ResolveCoopMatTune(L"off", true));
		CHECK(!ResolveCoopMatTune(L"false", true));
		CHECK(ResolveCoopMatTune(L"bogus", true));
		CHECK(!ResolveCoopMatTune(L"bogus", false));

		// ParseCoopMatSwizzle: OFF -> always 8; ON -> 4 default, env overrides 0..32
		CHECK(ParseCoopMatSwizzle(L"", false) == 8u);
		CHECK(ParseCoopMatSwizzle(L"4", false) == 8u);
		CHECK(ParseCoopMatSwizzle(L"", true) == 4u);
		CHECK(ParseCoopMatSwizzle(L"0", true) == 0u);
		CHECK(ParseCoopMatSwizzle(L"1", true) == 0u);
		CHECK(ParseCoopMatSwizzle(L"off", true) == 0u);
		CHECK(ParseCoopMatSwizzle(L" 8 ", true) == 8u);
		CHECK(ParseCoopMatSwizzle(L"16", true) == 16u);
		CHECK(ParseCoopMatSwizzle(L"64", true) == 32u);
		CHECK(ParseCoopMatSwizzle(L"abc", true) == 4u);

		// SelectFlowTileHForWidth: tune OFF -> 8; tune ON -> <=2048: 4, <=3072: 8, >3072: 16
		CHECK(SelectFlowTileHForWidth(1920u, false) == 8u);
		CHECK(SelectFlowTileHForWidth(3840u, false) == 8u);
		CHECK(SelectFlowTileHForWidth(0u, true) == 8u);
		CHECK(SelectFlowTileHForWidth(1280u, true) == 4u);
		CHECK(SelectFlowTileHForWidth(1920u, true) == 4u);
		CHECK(SelectFlowTileHForWidth(2048u, true) == 4u);
		CHECK(SelectFlowTileHForWidth(2049u, true) == 8u);
		CHECK(SelectFlowTileHForWidth(2560u, true) == 8u);
		CHECK(SelectFlowTileHForWidth(3072u, true) == 8u);
		CHECK(SelectFlowTileHForWidth(3073u, true) == 16u);
		CHECK(SelectFlowTileHForWidth(3840u, true) == 16u);
		CHECK(SelectFlowTileHForWidth(7680u, true) == 16u);

		// ComputeCoopMatLayerOps & ComputeCoopMatTops
		CHECK(ComputeCoopMatLayerOps(0u, 100u, 100u) == 0u);
		CHECK(ComputeCoopMatLayerOps(18u, 100u, 100u) == 0u);
		CHECK(ComputeCoopMatLayerOps(1u, 0u, 100u) == 0u);
		// Layer 1 (L_aa016078, pool2x2=1, 1->1 block): 4 * W * H * 9 * 16 * 16 * 2
		CHECK(ComputeCoopMatLayerOps(1u, 100u, 50u) == 4ULL * 100ULL * 50ULL * 9ULL * 16ULL * 16ULL * 2ULL);
		// Layer 5 (L_50f0c205, pool2x2=0, 8->4 blocks): W * H * 9 * 128 * 64 * 2
		CHECK(ComputeCoopMatLayerOps(5u, 64u, 32u) == 64ULL * 32ULL * 9ULL * 128ULL * 64ULL * 2ULL);
		// Layer 12 (L_fc1b8a04, Flow 14->14 blocks = 224->224 ch): W * H * 9 * 224 * 224 * 2
		const uint64_t flowOps = ComputeCoopMatLayerOps(12u, 480u, 270u);
		CHECK(flowOps == 480ULL * 270ULL * 9ULL * 224ULL * 224ULL * 2ULL);
		// Layer 15 (L_flow16_acc17, Flow 4->4 blocks = 64->64 ch): W * H * 9 * 64 * 64 * 2
		CHECK(ComputeCoopMatLayerOps(15u, 240u, 135u) == 240ULL * 135ULL * 9ULL * 64ULL * 64ULL * 2ULL);
		// TOPS: 1e12 ops in 1e6 us (1s) == 1.0 TOPS; 1e11 ops in 1000 us == 100.0 TOPS
		CHECK(ComputeCoopMatTops(0u, 100.0) == 0.0);
		CHECK(ComputeCoopMatTops(1000000ULL, 0.0) == 0.0);
		CHECK(std::abs(ComputeCoopMatTops(1000000000000ULL, 1000000.0) - 1.0) < 1e-9);
		CHECK(std::abs(ComputeCoopMatTops(100000000000ULL, 1000.0) - 100.0) < 1e-9);

		// CoopLayerUsWindow: 1-in-300 sampling and 10s reporting cadence
		CHECK(CoopLayerUsWindow::ShouldSample(0u));
		CHECK(!CoopLayerUsWindow::ShouldSample(1u));
		CHECK(!CoopLayerUsWindow::ShouldSample(299u));
		CHECK(CoopLayerUsWindow::ShouldSample(300u));
		CHECK(!CoopLayerUsWindow::ShouldSample(301u));
		CHECK(CoopLayerUsWindow::ShouldSample(600u));

		CoopLayerUsWindow usWin{};
		usWin.AddLaunch(12u, 2000.0, 480u, 270u);
		usWin.AddLaunch(15u, 500.0, 240u, 135u);
		auto r1 = usWin.EndSampledBatch(1000u);
		CHECK(!r1.ready);
		usWin.AddLaunch(12u, 3000.0, 480u, 270u);
		usWin.AddLaunch(15u, 500.0, 240u, 135u);
		auto r2 = usWin.EndSampledBatch(10999u);
		CHECK(!r2.ready);
		usWin.AddLaunch(12u, 1000.0, 480u, 270u);
		usWin.AddLaunch(15u, 500.0, 240u, 135u);
		auto r3 = usWin.EndSampledBatch(11000u);
		CHECK(r3.ready);
		CHECK(r3.samples == 3u);
		CHECK(r3.entryCount == 2u);
		CHECK(r3.entries[0].layer == 12u);
		CHECK(r3.entries[1].layer == 15u);
		CHECK(std::abs(r3.entries[0].usPerBatch - 2000.0) < 1e-6);
		CHECK(std::abs(r3.entries[1].usPerBatch - 500.0) < 1e-6);
		CHECK(std::abs(r3.totalUs - 2500.0) < 1e-6);
		CHECK(r3.totalTops > 0.0);
		// Window resets after emitting
		CHECK(usWin.samples == 0u);
	}

	// v17r61: SplatPaddedPolicy (splat classification, HalfInputs gating, HudTimingWanted)
	{
		using namespace xefg_splat_policy;
		CHECK(IsKnownSplatByteSize(4000u));
		CHECK(IsKnownSplatByteSize(4008u));
		CHECK(IsKnownSplatByteSize(4012u));
		CHECK(!IsKnownSplatByteSize(3996u));
		CHECK(ClassifyNativeSplat(4000u, "00000000") == SplatKind::Native4000);
		CHECK(ClassifyNativeSplat(4008u, kNativeSplatStandardSha256) == SplatKind::MotionAwareStandard);
		CHECK(ClassifyNativeSplat(4008u, "deadbeef") == SplatKind::None);
		CHECK(ClassifyNativeSplat(4012u, kNativeSplatInvertedSha256) == SplatKind::MotionAwareInverted);
		CHECK(ParseSplatPadOverride("0") == SplatPadOverride::ForceOff);
		CHECK(ParseSplatPadOverride("off") == SplatPadOverride::ForceOff);
		CHECK(ParseSplatPadOverride("1") == SplatPadOverride::ForceOn);
		CHECK(ParseSplatPadOverride("on") == SplatPadOverride::ForceOn);
		CHECK(ParseSplatPadOverride("auto") == SplatPadOverride::Auto);
		CHECK(ParseSplatPadOverride("") == SplatPadOverride::Auto);

		const auto d1 = ResolveHalfInputsAndPadSplat(1920u, 1080u, 1920u, 1080u, 1920u, 1080u, false, true, SplatPadOverride::Auto);
		CHECK(!d1.smallInputs && d1.halfUsable && !d1.runHalfInputs && !d1.padSplat && !d1.deniedNoPaddedSplat);
		CHECK(std::string_view(HalfInputsSummaryTag(d1)) == "0");

		const auto d2 = ResolveHalfInputsAndPadSplat(1920u, 1080u, 960u, 540u, 960u, 540u, false, true, SplatPadOverride::Auto);
		CHECK(d2.smallInputs && !d2.halfUsable && !d2.runHalfInputs && d2.padSplat && !d2.deniedNoPaddedSplat);

		const auto d3 = ResolveHalfInputsAndPadSplat(1920u, 1080u, 960u, 540u, 960u, 540u, false, true, SplatPadOverride::ForceOff);
		CHECK(d3.smallInputs && !d3.padSplat);

		const auto d4 = ResolveHalfInputsAndPadSplat(1920u, 1080u, 1920u, 1080u, 1920u, 1080u, true, true, SplatPadOverride::Auto);
		CHECK(d4.halfUsable && d4.runHalfInputs && d4.padSplat && !d4.deniedNoPaddedSplat);
		CHECK(std::string_view(HalfInputsSummaryTag(d4)) == "1");

		const auto dNoPad = ResolveHalfInputsAndPadSplat(1920u, 1080u, 1920u, 1080u, 1920u, 1080u, true, false, SplatPadOverride::Auto);
		CHECK(!dNoPad.runHalfInputs && !dNoPad.padSplat && dNoPad.deniedNoPaddedSplat);
		CHECK(std::string_view(HalfInputsSummaryTag(dNoPad)) == "no_padded_splat");

		const auto dForceOff = ResolveHalfInputsAndPadSplat(1920u, 1080u, 1920u, 1080u, 1920u, 1080u, true, true, SplatPadOverride::ForceOff);
		CHECK(!dForceOff.runHalfInputs && !dForceOff.padSplat && dForceOff.deniedNoPaddedSplat);
		CHECK(std::string_view(HalfInputsSummaryTag(dForceOff)) == "no_padded_splat");

		const auto dForceOn = ResolveHalfInputsAndPadSplat(1920u, 1080u, 1920u, 1080u, 1920u, 1080u, false, true, SplatPadOverride::ForceOn);
		CHECK(!dForceOn.runHalfInputs && dForceOn.padSplat);

		// Depth and motion vectors of different sizes: an upscaler's depth with vectors of the output's size, and the other way round
		CHECK(SharedInputSide(1280u, 1920u) == 1280u && SharedInputSide(1920u, 1280u) == 1280u && SharedInputSide(1920u, 640u) == 960u);
		CHECK(SharedInputSide(1081u, 200u) == 541u && SharedInputSide(7u, 7u) == 7u && SharedInputSide(1u, 9u) == 1u && SharedInputSide(0xFFFFFFFFu, 1u) == 0x80000000u);
		// The jitter counts in cells of the depth that XeFG gets: half of it at half the size, the game's own where nothing is resized
		CHECK(JitterInCells(0.4f, 3840u, 1920u) == 0.2f && JitterInCells(-0.25f, 1920u, 3840u) == -0.5f &&
			JitterInCells(0.3f, 1280u, 1280u) == 0.3f && JitterInCells(0.3f, 0u, 1280u) == 0.3f && JitterInCells(0.3f, 1280u, 0u) == 0.3f);
		for (uint32_t depth = 1; depth < 200u; ++depth)
			for (uint32_t vectors = 1; vectors < 200u; ++vectors)
			{
				const uint32_t side = SharedInputSide(depth, vectors);
				CHECK(side <= depth && side * 2u >= depth && side >= (depth < vectors ? depth : vectors)); // HalfInputs.hlsl's blocks: one or two pixels
			}

		CHECK(!HudTimingWanted(1000ull, 0ull));
		CHECK(HudTimingWanted(1000ull, 1000ull));
		CHECK(HudTimingWanted(2999ull, 1000ull));
		CHECK(!HudTimingWanted(3000ull, 1000ull));
		CHECK(!HudTimingWanted(999ull, 1000ull));
	}

	// v17r71: RDNA 3 per-layer amd_ext guard removed (RX 7800 XT v17r63: Run 4 per-layer forced ~150 FPS clean
	// [>=146 FPS gate]; A/B median real stock 5.113 ms / per-layer 4.016 ms / chain 4.011 ms; synthetic 17/17 EXACT).
	// Plus VRAM drift scene-load fix and fg_reset policy.
	{
		using namespace xefg_unet_chain;
		// 1. RDNA 3 + amd_ext always allows per-layer regardless of chain state, Vulkan bridge, or XEFG_RDNA3_PERLAYER
		for (auto st : { ChainInstallState::Idle, ChainInstallState::Compiling, ChainInstallState::SelfTestPending, ChainInstallState::Ready, ChainInstallState::Unavailable })
		{
			for (bool chainActive : { false, true })
			{
				for (bool chainFailed : { false, true })
				{
					for (bool vkAvail : { false, true })
					{
						for (bool forceEnv : { false, true })
						{
							const auto a = ResolveRdna3PerLayerGuard(UNetArch::Rdna3, true, st, chainActive, chainFailed, vkAvail, forceEnv);
							CHECK(a == Rdna3PerLayerGuardAction::AllowPerLayer);
							CHECK(!ShouldGuardPerLayerToStock(a));
							CHECK(std::string_view(Rdna3PerLayerGuardFallbackName(a)) == "none");
						}
					}
				}
			}
		}

		// 2. Helper mapping checks remain consistent
		CHECK(!ShouldGuardPerLayerToStock(Rdna3PerLayerGuardAction::AllowPerLayer));
		CHECK(ShouldGuardPerLayerToStock(Rdna3PerLayerGuardAction::WarmupChainOnStock));
		CHECK(ShouldGuardPerLayerToStock(Rdna3PerLayerGuardAction::FallbackStockDxil));
		CHECK(!ShouldGuardPerLayerToStock(Rdna3PerLayerGuardAction::FallbackVulkanBridge));
		CHECK(std::string_view(Rdna3PerLayerGuardFallbackName(Rdna3PerLayerGuardAction::FallbackVulkanBridge)) == "vulkan_bridge");
		CHECK(std::string_view(Rdna3PerLayerGuardFallbackName(Rdna3PerLayerGuardAction::FallbackStockDxil)) == "stock");
		CHECK(std::string_view(Rdna3PerLayerGuardFallbackName(Rdna3PerLayerGuardAction::WarmupChainOnStock)) == "stock");

		// 3. RDNA 4, non-RDNA3, and non-amd_ext backends also return AllowPerLayer
		CHECK(ResolveRdna3PerLayerGuard(UNetArch::Rdna4, true, ChainInstallState::Unavailable, false, false, true, false) == Rdna3PerLayerGuardAction::AllowPerLayer);
		CHECK(ResolveRdna3PerLayerGuard(UNetArch::Rdna4, true, ChainInstallState::Unavailable, false, true, false, false) == Rdna3PerLayerGuardAction::AllowPerLayer);
		CHECK(ResolveRdna3PerLayerGuard(UNetArch::None, true, ChainInstallState::Unavailable, false, false, true, false) == Rdna3PerLayerGuardAction::AllowPerLayer);
		CHECK(ResolveRdna3PerLayerGuard(UNetArch::Rdna3, false, ChainInstallState::Unavailable, false, false, true, false) == Rdna3PerLayerGuardAction::AllowPerLayer);

		// 7. VRAM drift warning fix: Hell is Us scene load (4218 -> 7626 MiB then flat) must NOT emit 0-streak warning
		VulkanPolicy::VramDriftTracker sceneJump;
		for (int i = 0; i < 16; ++i)
			sceneJump.Sample(4218u, 16384u, 8u);
		bool anySceneWarn = false;
		for (int w = 1; w <= 20; ++w)
		{
			VulkanPolicy::VramDriftReport r{};
			for (int i = 0; i < 30; ++i)
				r = sceneJump.Sample(7626u, 16384u, 8u);
			if (r.warn)
				anySceneWarn = true;
			if (w >= 2)
				CHECK(r.risingStreak == 0u);
		}
		CHECK(!anySceneWarn);

		// Slow sustained leak still warns AND reports risingStreak > 0
		VulkanPolicy::VramDriftTracker sustainedSlow;
		for (int i = 0; i < 16; ++i)
			sustainedSlow.Sample(5000u, 16384u, 8u);
		VulkanPolicy::VramDriftReport slowOut{};
		for (int w = 1; w <= 10; ++w)
			for (int i = 0; i < 30; ++i)
				slowOut = sustainedSlow.Sample(5000u + uint32_t(w * 60), 16384u, 8u);
		CHECK(slowOut.ready && slowOut.warn && slowOut.risingStreak >= 3u);

		// 8. FgResetPolicy: multi-reason formatting + streak/change coalescing
		CHECK(FgResetPolicy::FormatReasons(0u).empty());
		CHECK(FgResetPolicy::FormatReasons(FgResetPolicy::kGameReset) == "game_reset");
		CHECK(FgResetPolicy::FormatReasons(FgResetPolicy::kGameReset | FgResetPolicy::kSubrect | FgResetPolicy::kHudlessMismatch) ==
			"game_reset,subrect,hudless_mismatch");
		CHECK(FgResetPolicy::FormatReasons(FgResetPolicy::kLongPause | FgResetPolicy::kCameraCut | FgResetPolicy::kGhostBuster | FgResetPolicy::kUiCooldown) ==
			"long_pause,camera_cut,ghostbuster,ui_cooldown");

		FgResetPolicy::Tracker tr;
		CHECK(!tr.Observe(true, 0u));
		CHECK(!tr.Observe(false, 0u));
		CHECK(tr.Observe(false, FgResetPolicy::kGameReset));
		CHECK(!tr.Observe(false, FgResetPolicy::kGameReset));
		CHECK(tr.Observe(false, FgResetPolicy::kGameReset | FgResetPolicy::kSubrect));
		CHECK(!tr.Observe(false, FgResetPolicy::kGameReset | FgResetPolicy::kSubrect));
		CHECK(tr.Observe(false, FgResetPolicy::kUiCooldown));
		CHECK(!tr.Observe(true, 0u));
		CHECK(tr.Observe(false, FgResetPolicy::kUiCooldown));
	}

	// v17r64: RDNA 2 Vulkan coopmat opt-in, CUDA layer mask, CUDA crash-latch, and game_reset_storm + continuous fg_reset
	{
		// Item 9: AllowVulkanCoopMatrix — RDNA 2 blocked by default, allowed with opt-in; other archs unchanged
		CHECK(!VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73BFu, "AMD Radeon RX 6800 XT"));
		CHECK(!VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73BFu, "AMD Radeon RX 6800 XT", false));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73BFu, "AMD Radeon RX 6800 XT", true));
		CHECK(!VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73DFu, "AMD Radeon RX 6700 XT", false));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x73DFu, "AMD Radeon RX 6700 XT", true));
		// Other architectures unchanged regardless of rdna2OptIn
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x747Eu, "AMD Radeon RX 7800 XT", false));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x747Eu, "AMD Radeon RX 7800 XT", true));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x1002u, 0x7550u, "AMD Radeon RX 9070 XT", false));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x8086u, 0x56A0u, "Intel Arc A770", false));
		CHECK(VulkanPolicy::AllowVulkanCoopMatrix(0x10DEu, 0x2684u, "NVIDIA GeForce RTX 4090", false));
		CHECK(!VulkanPolicy::ParseRdna2CoopMatOptIn(L""));
		CHECK(!VulkanPolicy::ParseRdna2CoopMatOptIn(L"0"));
		CHECK(VulkanPolicy::ParseRdna2CoopMatOptIn(L"1"));
		CHECK(VulkanPolicy::ParseRdna2CoopMatOptIn(L" true "));

		// Item 5: XEFG_CUDA_LAYER_OFF parsing (e.g. Flow layers 11/12/13)
		const auto cudaMask = xefg_cuda_policy::ParseCudaLayerOffDetailed("fc1b8a04, 3459485, 3452733");
		CHECK(cudaMask.unknown.empty());
		CHECK(cudaMask.offMask == ((1u << 11) | (1u << 12) | (1u << 13)));
		CHECK(xefg_cuda_policy::ParseCudaLayerOff("flow") == ((1u << 11) | (1u << 12) | (1u << 13) | (1u << 14) | (1u << 15) | (1u << 16)));

		// Item 6: CUDA crash-latch keyed by (build, device_id, driver_version) + XEFG_CUDA_FORCE=1 override
		const xefg_cuda_policy::CrashLatchKey k1{ "Dec 12 2026 07:13:11", 0x2484u, "32.0.15.6636" };
		const std::string serialized = xefg_cuda_policy::FormatCrashLatchRecord({ true, k1 });
		const auto parsed = xefg_cuda_policy::ParseCrashLatchRecord(serialized);
		CHECK(parsed.armed && parsed.key == k1);
		CHECK(xefg_cuda_policy::EvaluateCrashLatch(parsed, k1, false) == xefg_cuda_policy::CrashLatchDecision::LatchedOff);
		CHECK(xefg_cuda_policy::EvaluateCrashLatch(parsed, k1, true) == xefg_cuda_policy::CrashLatchDecision::ForceOverride);
		// Different build, device, or driver automatically clears/ignores old latch
		const xefg_cuda_policy::CrashLatchKey kNewBuild{ "Dec 13 2026 09:00:00", 0x2484u, "32.0.15.6636" };
		const xefg_cuda_policy::CrashLatchKey kNewDev{ "Dec 12 2026 07:13:11", 0x2206u, "32.0.15.6636" };
		const xefg_cuda_policy::CrashLatchKey kNewDrv{ "Dec 12 2026 07:13:11", 0x2484u, "32.0.15.7216" };
		CHECK(xefg_cuda_policy::EvaluateCrashLatch(parsed, kNewBuild, false) == xefg_cuda_policy::CrashLatchDecision::Proceed);
		CHECK(xefg_cuda_policy::EvaluateCrashLatch(parsed, kNewDev, false) == xefg_cuda_policy::CrashLatchDecision::Proceed);
		CHECK(xefg_cuda_policy::EvaluateCrashLatch(parsed, kNewDrv, false) == xefg_cuda_policy::CrashLatchDecision::Proceed);
		CHECK(xefg_cuda_policy::IsForceOverrideEnvValue(L" 1 "));
		CHECK(!xefg_cuda_policy::IsForceOverrideEnvValue(L"0"));

		// Item 7: GameResetStormDetector (> 30 consecutive DLSSG.Reset frames) + Tracker logging with pairValid=true
		FgResetPolicy::GameResetStormDetector storm;
		for (uint32_t i = 1; i <= FgResetPolicy::kGameResetStormThreshold; ++i)
		{
			const auto r = storm.Observe(true, false);
			CHECK(r.effectiveGameReset && !r.stormActive && !r.justEnteredStorm);
		}
		const auto entered = storm.Observe(true, false);
		CHECK(!entered.effectiveGameReset && entered.stormActive && entered.justEnteredStorm && entered.consecutiveFrames == 31u);
		const auto stayed = storm.Observe(true, false);
		CHECK(!stayed.effectiveGameReset && stayed.stormActive && !stayed.justEnteredStorm);
		// Clearing DLSSG.Reset resets storm counter
		const auto cleared = storm.Observe(false, false);
		CHECK(!cleared.effectiveGameReset && !cleared.stormActive);
		const auto fresh = storm.Observe(true, false);
		CHECK(fresh.effectiveGameReset && !fresh.stormActive);

		// Tracker logs continuous reset reason even when pairValid stayed true
		FgResetPolicy::Tracker trCont;
		CHECK(trCont.Observe(true, FgResetPolicy::kSubrect));
		CHECK(!trCont.Observe(true, FgResetPolicy::kSubrect));
		CHECK(!trCont.Observe(true, 0u));
		CHECK(trCont.Observe(true, FgResetPolicy::kSubrect));
	}

	// v17r65/v17r66: DP4A Performance (model 18 stock + ShareFlows/FlowUp/PaddedSplat, NO matrix cores)
	{
		using namespace xefg_dp4a_perf;

		// Hard guard on RDNA 3 (all matrix backends available): NEVER selects amd_ext, linalg, or coopmat
		RouteInput rdna3{};
		rdna3.requestedPath = kPathDp4aPerformance;
		rdna3.vendorId = kVendorAmd;
		rdna3.isRdna3 = true;
		rdna3.hasAmdExt = true;
		rdna3.hasLinAlg = true;
		rdna3.hasCoopMat = true;
		const auto d3 = ResolveRoute(rdna3);
		CHECK(d3.active && !d3.matrixAllowed && d3.matrixBackend == MatrixBackend::None && d3.model == 18);

		// Hard guard on RDNA 4 (all matrix backends available): NEVER selects amd_ext, linalg, or coopmat
		RouteInput rdna4 = rdna3;
		rdna4.isRdna3 = false;
		rdna4.isRdna4 = true;
		const auto d4 = ResolveRoute(rdna4);
		CHECK(d4.active && !d4.matrixAllowed && d4.matrixBackend == MatrixBackend::None && d4.model == 18);

		// Hard guard on NVIDIA RTX: NEVER selects cuda tensor backend
		RouteInput rtx{};
		rtx.requestedPath = kPathDp4aPerformance;
		rtx.vendorId = 0x10DEu;
		rtx.hasCuda = true;
		const auto dRtx = ResolveRoute(rtx);
		CHECK(dRtx.active && !dRtx.matrixAllowed && dRtx.matrixBackend == MatrixBackend::None && dRtx.model == 18);

		// Env disable turns route off while keeping matrixAllowed=false
		RouteInput envOff = rdna3;
		envOff.envDisabled = true;
		const auto dOff = ResolveRoute(envOff);
		CHECK(!dOff.active && !dOff.matrixAllowed && dOff.matrixBackend == MatrixBackend::None);

		// GuardMatrixBackend strips every matrix backend on Dp4aPerformance (5) and Fallback (2), preserves on WMMA (4)
		CHECK(GuardMatrixBackend(kPathDp4aPerformance, MatrixBackend::AmdDriverExt) == MatrixBackend::None);
		CHECK(GuardMatrixBackend(kPathDp4aPerformance, MatrixBackend::DirectXLinAlg) == MatrixBackend::None);
		CHECK(GuardMatrixBackend(kPathDp4aPerformance, MatrixBackend::VulkanCoopMat) == MatrixBackend::None);
		CHECK(GuardMatrixBackend(kPathDp4aPerformance, MatrixBackend::CudaTensor) == MatrixBackend::None);
		CHECK(GuardMatrixBackend(kPathFallback, MatrixBackend::AmdDriverExt) == MatrixBackend::None);
		CHECK(GuardMatrixBackend(kPathWmma, MatrixBackend::AmdDriverExt) == MatrixBackend::AmdDriverExt);
		CHECK(GuardMatrixBackend(kPathWmma, MatrixBackend::DirectXLinAlg) == MatrixBackend::DirectXLinAlg);
		CHECK(GuardMatrixBackend(kPathWmma, MatrixBackend::VulkanCoopMat) == MatrixBackend::VulkanCoopMat);

		// NeedsD3D12PortInstall must be false for Dp4aPerformance (model 18)
		CHECK(!VulkanPolicy::NeedsD3D12PortInstall(kPathDp4aPerformance, false));
		CHECK(!VulkanPolicy::NeedsD3D12PortInstall(kPathDp4aPerformance, true));

		// Host route treats Dp4aPerformance as model 18 with CUDA=false and WMMA=false
		XeFgHost::HostInitModelInput hostIn{};
		hostIn.hostAttached = true;
		hostIn.mfgPortInstalled = true;
		hostIn.unlockSucceeded = true;
		hostIn.unlockedMax = 4u;
		hostIn.requestedMaxInterpolated = 3u;
		hostIn.effectivePath = XeFgHost::HostPathPreference::Dp4aPerformance;
		hostIn.cudaReady = true;
		hostIn.wmmaReady = true;
		const auto hostDec = XeFgHost::SelectHostInitModel(hostIn);
		CHECK(hostDec.model == 18 && !hostDec.useCuda && !hostDec.useWmma && hostDec.overrideToDp4a);

		// v17r66: Auto-select gate switches RDNA 2 on D3D12 ONLY when user is on Auto (!userExplicitPath)
		CHECK(ShouldAutoSelectDp4aPerformance(kVendorAmd, true, true, false));
		CHECK(!ShouldAutoSelectDp4aPerformance(kVendorAmd, true, true, true));   // saved INI choice wins
		CHECK(!ShouldAutoSelectDp4aPerformance(kVendorAmd, true, false, false)); // Vulkan stays Fallback
		CHECK(!ShouldAutoSelectDp4aPerformance(kVendorAmd, false, true, false)); // RDNA 3/4 stays WMMA
		CHECK(!ShouldAutoSelectDp4aPerformance(0x10DEu, false, true, false));    // NVIDIA stays CUDA

		// v17r66: Fallback (conservative) vs DP4A Performance (optimized) + explicit user/env override precedence
		const auto fbDefault = ResolveDp4aFeatures({ kPathFallback, true, false, -1 });
		CHECK(!fbDefault.wantShareFlows && !fbDefault.wantFlowUp && fbDefault.allowPaddedSplat && fbDefault.conservativeFallback);

		const auto fbShareOn = ResolveDp4aFeatures({ kPathFallback, true, true, -1 });
		CHECK(fbShareOn.wantShareFlows && fbShareOn.wantFlowUp && fbShareOn.allowPaddedSplat && !fbShareOn.conservativeFallback);

		// The padded edges: not with XEFG_SPLAT_PAD=0, nor by themselves where DP4A Performance fell back
		CHECK(!ResolveDp4aFeatures({ kPathFallback, true, false, 0 }).allowPaddedSplat);
		CHECK(!ResolveDp4aFeatures({ kPathFallback, true, false, -1, true }).allowPaddedSplat);
		CHECK(ResolveDp4aFeatures({ kPathFallback, true, false, 1, true }).allowPaddedSplat);
		// Nor with DirectX 12's Faster motion splat, which wouldn't run with it
		CHECK(!ResolveDp4aFeatures({ kPathFallback, true, false, -1, false, true }).allowPaddedSplat);
		CHECK(!ResolveDp4aFeatures({ kPathDp4aPerformance, true, false, -1, false, true }).allowPaddedSplat);
		CHECK(ResolveDp4aFeatures({ kPathDp4aPerformance, true, false, 1, false, true }).allowPaddedSplat);

		const auto perfDefault = ResolveDp4aFeatures({ kPathDp4aPerformance, true, false, -1 });
		CHECK(perfDefault.wantShareFlows && perfDefault.wantFlowUp && perfDefault.allowPaddedSplat && !perfDefault.conservativeFallback);

		const auto perfShareOff = ResolveDp4aFeatures({ kPathDp4aPerformance, false, true, -1 });
		CHECK(!perfShareOff.wantShareFlows && perfShareOff.wantFlowUp && perfShareOff.allowPaddedSplat);

		const auto perfPadOff = ResolveDp4aFeatures({ kPathDp4aPerformance, true, false, 0 });
		CHECK(perfPadOff.wantShareFlows && perfPadOff.wantFlowUp && !perfPadOff.allowPaddedSplat);

		// v17r66: Log and menu hint formatting
		CHECK(FormatDp4aPerfLogFields(true, true, true) ==
			"\"matrix\":\"off\",\"share_flows\":true,\"flow_up\":true,\"padded_splat\":true");
		CHECK(FormatDp4aPerfLogFields(true, false, true) ==
			"\"matrix\":\"off\",\"share_flows\":true,\"flow_up\":false,\"padded_splat\":true");
		CHECK(FormatFallbackLogFields(false, false, false, true) ==
			"\"share_flows\":false,\"flow_up\":false,\"padded_splat\":false,\"reason\":\"conservative\"");
		CHECK(FormatFallbackLogFields(true, true, false, false) ==
			"\"share_flows\":true,\"flow_up\":true,\"padded_splat\":false,\"reason\":\"user_override\"");
		CHECK(FormatDisabledFeaturesHint(true, true, true).empty());
		CHECK(FormatDisabledFeaturesHint(true, false, true) == "FlowUp unavailable on this GPU");
		CHECK(FormatDisabledFeaturesHint(true, false, false) == "FlowUp unavailable on this GPU");
		CHECK(FormatDisabledFeaturesHint(true, true, false).empty());
		CHECK(FormatDisabledFeaturesHint(false, true, true) == "Share flows disabled");
		CHECK(FormatPaddedSplatUnavailableInfo("1.3.4") == "Padded splat: not available with XeFG 1.3.4");
		CHECK(FormatPaddedSplatUnavailableInfo("") == "Padded splat: not available with this XeFG version");

		// v17r67: Shared CrashLatchPolicy evaluation (same key, different key, force override)
		{
			using namespace xefg_crash_latch;
			const CrashLatchKey k1{ "Dec 12 2026 10:00:00", 0x73DFu, "32.0.12033.1030" };
			const CrashLatchRecord armed{ true, k1 };
			const std::string ser = FormatCrashLatchRecord(armed);
			const CrashLatchRecord parsed = ParseCrashLatchRecord(ser);
			CHECK(parsed.armed && parsed.key == k1);
			CHECK(EvaluateCrashLatch(parsed, k1, false) == CrashLatchDecision::LatchedOff);
			CHECK(EvaluateCrashLatch(parsed, k1, true) == CrashLatchDecision::ForceOverride);
			CrashLatchKey kDiffDriver = k1;
			kDiffDriver.driverVersion = "32.0.13000.1000";
			CHECK(EvaluateCrashLatch(parsed, kDiffDriver, false) == CrashLatchDecision::Proceed);
			CrashLatchKey kDiffDevice = k1;
			kDiffDevice.deviceId = 0x73BFu;
			CHECK(EvaluateCrashLatch(parsed, kDiffDevice, false) == CrashLatchDecision::Proceed);
			CrashLatchKey kDiffBuild = k1;
			kDiffBuild.build = "Dec 13 2026 10:00:00";
			CHECK(EvaluateCrashLatch(parsed, kDiffBuild, false) == CrashLatchDecision::Proceed);
			// A legacy marker survives two real fallback sessions. Merely
			// launching a menu does not debit a session or consume a retry.
			using Decision = CrashLatchDecision;
			const auto legacy = ser.substr(0, ser.find("latched_sessions="));
			auto disk = legacy;
			unsigned writes = 0;
			auto persist = [&](const CrashLatchRecord& rec) {
				++writes;
				disk = FormatCrashLatchRecord(rec);
			};
			const auto old = ParseCrashLatchRecord(legacy);
			CHECK(old.armed && old.key == k1 && !old.latchedSessions && !old.retries);
			CHECK(ParseCrashLatchRecord(legacy + "retries=1\n").latchedSessions == 0u);
			CHECK(ParseCrashLatchRecord(legacy + "latched_sessions=2\n").retries == 0u);
			CHECK(EvaluateCrashLatch({}, k1, true) == Decision::Proceed);
			CHECK(EvaluateCrashLatch({true, {}, 2, 1}, k1, false) == Decision::Proceed);
			CHECK(EvaluateCrashLatch(old, {}, false) == Decision::Proceed);
			CrashLatchSession first;
			CHECK(first.Begin({}, k1, false) == Decision::Proceed);
			persist(first.Arm());
			CHECK(disk == ser && writes == 1u);
			disk = legacy;
			for (unsigned n = 0; n < 2; ++n)
			{
				CrashLatchSession launcher;
				CHECK(launcher.Begin(ParseCrashLatchRecord(disk), k1, false) == Decision::LatchedOff);
				CHECK(writes == n + 1 && !launcher.counted);
				CrashLatchSession soft;
				CHECK(soft.Begin(ParseCrashLatchRecord(disk), k1, false) == Decision::LatchedOff);
				CHECK(!soft.Hard() && soft.Fields().find("\"hard\":false") != std::string::npos);
				for (int i = 0; i < 500; ++i)
					soft.CountFallback(persist);
				const auto after = ParseCrashLatchRecord(disk);
				CHECK(writes == n + 2 && after.latchedSessions == n + 1 && !after.retries);
				CHECK(soft.decision == Decision::LatchedOff && after.armed && after.key == k1);
			}
			CrashLatchSession retry;
			CHECK(retry.Begin(ParseCrashLatchRecord(disk), k1, false) == Decision::AutoRetry);
			retry.CountFallback(persist);
			CHECK(writes == 3u);
			CHECK(EvaluateCrashLatch(ParseCrashLatchRecord(disk), k1, true) == Decision::ForceOverride);
			persist(retry.Arm());
			const auto hardFile = disk;
			const auto hard = ParseCrashLatchRecord(disk);
			CHECK(hard.key == k1 && hard.armed && hard.retries == 1 && hard.latchedSessions == 0);
			CHECK(EvaluateCrashLatch(hard, k1, true) == Decision::ForceOverride);
			CHECK(EvaluateCrashLatch(hard, kDiffDriver, false) == Decision::Proceed);
			CHECK(EvaluateCrashLatch(hard, kDiffBuild, false) == Decision::Proceed);
			CHECK(EvaluateCrashLatch(hard, kDiffDevice, true) == Decision::Proceed);
			CHECK(EvaluateCrashLatch({true, k1, 9, 2}, k1, false) == Decision::LatchedOff);
			CHECK(EvaluateCrashLatch(ParseCrashLatchRecord(legacy + "latched_sessions=2\nretries=-1\n"),
				k1, false) == Decision::LatchedOff);
			CrashLatchSession blocked;
			for (int i = 0; i < 3; ++i)
			{
				CHECK(blocked.Begin(ParseCrashLatchRecord(disk), k1, false) == Decision::LatchedOff);
				CHECK(blocked.Hard() && blocked.Fields().find("\"hard\":true") != std::string::npos);
				for (int j = 0; j < 500; ++j)
					blocked.CountFallback(persist);
				CHECK(writes == 4u && disk == hardFile && !blocked.counted);
			}
			blocked.Reset(); // explicit Retry
			disk.clear();
			CHECK(blocked.decision == Decision::Proceed && !blocked.record.armed && !blocked.record.retries);
			CHECK(EvaluateCrashLatch(ParseCrashLatchRecord(disk), k1, false) == Decision::Proceed);
			CHECK(blocked.Arm().retries == 0 && blocked.record.key == k1);
			CHECK(retry.Begin({true, k1, 2, 0}, k1, false) == Decision::AutoRetry);
			CHECK(retry.Arm().retries == 1);
			retry.Reset(); // successful stable run / clean disarm
			CHECK(retry.decision == Decision::Proceed && retry.record.retries == 0 && !retry.record.armed);

			CHECK(IsForceOverrideEnvValue(L"1") && IsForceOverrideEnvValue(L"true") && !IsForceOverrideEnvValue(L"0"));
		}

		// A kernel that crashes the driver is the only one that is left out in the next sessions. Sessions that end inside of a kernel
		// are played through with nothing but the file between them
		{
			using namespace xefg_crash_latch;
			const CrashLatchKey card{ "Dec 29 2026 04:00:00", 0x73DFu, "32.0.12033.1030" };
			const std::vector<std::string> all{ "D12NetCoarseDown", "D12NetRefineConv", "D12NetUNet7", "D12NetUNet9" };
			std::string disk;
			struct Result { std::vector<std::string> ran; uint32_t named = 0; bool crashed = false; std::string leftOut; };
			const auto play = [&](const std::vector<std::string>& bad, const CrashLatchKey& key, bool force = false) {
				Result r{};
				KernelLatchSession latch{};
				const auto save = [&] { if (latch.Changed()) disk = latch.Text(); };
				r.named = latch.Begin(ParseKernelLatchRecord(disk), key, force);
				save();
				r.leftOut = latch.LeftOut();
				for (const auto& name : all)
				{
					const bool allowed = latch.Allowed(name);
					save();
					if (!allowed)
						continue;
					latch.Enter(name);
					save();
					if (std::find(bad.begin(), bad.end(), name) != bad.end())
					{
						r.crashed = true;
						return r; // nothing after this runs
					}
					latch.Leave(name);
					save();
					r.ran.push_back(name);
				}
				latch.CleanExit();
				save();
				return r;
			};
			const std::vector<std::string> bad{ "D12NetUNet7" }, rest{ all[0], all[1], all[3] };

			// Nothing crashes, nothing is left behind
			auto r = play({}, card);
			CHECK(r.ran == all && !r.named && disk.empty());
			// One crashes: twice without it and with all the others, then its one retry
			CHECK(play(bad, card).crashed && disk.find("kernel=D12NetUNet7 open 0 0\n") != std::string::npos);
			r = play(bad, card);
			CHECK(!r.crashed && r.named == 1u && r.ran == rest && r.leftOut == "D12NetUNet7");
			r = play(bad, card);
			CHECK(!r.crashed && r.named == 0u && r.ran == rest);
			CHECK(play(bad, card).crashed);
			// That was the last one: from here on it stays out
			for (int i = 0; i < 6; ++i)
			{
				r = play(bad, card);
				CHECK(!r.crashed && r.ran == rest && r.named == (i ? 0u : 1u));
			}
			CHECK(disk.find("kernel=D12NetUNet7 off 0 1\n") != std::string::npos);
			// Unless it's asked for by force, or the driver, the card or the mod is another
			const std::string kept = disk;
			CHECK(play(bad, card, true).crashed);
			disk = kept;
			for (int i = 0; i < 3; ++i)
			{
				CrashLatchKey other = card;
				(i == 0 ? other.driverVersion : other.build) = "other";
				if (i == 2)
					other = { card.build, 0x73BFu, card.driverVersion };
				disk = kept;
				r = play({}, other);
				CHECK(r.ran == all && r.leftOut.empty() && !r.named && disk.empty());
			}
			// A retry that goes well clears it
			disk.clear();
			CHECK(play(bad, card).crashed);
			play(bad, card);
			play(bad, card);
			CHECK(play({}, card).ran == all && disk.empty());

			// Two are open when it crashes, one of them is to blame. Both are out, are retried in sessions of their own, and only the bad one stays out
			{
				KernelLatchSession two{};
				two.Begin({}, card, false);
				two.Enter(all[0]);
				two.Enter(all[2]);
				disk = two.Text();
			}
			r = play(bad, card);
			CHECK(!r.crashed && r.named == 2u && r.ran == (std::vector<std::string>{ all[1], all[3] }));
			CHECK(!play(bad, card).crashed);
			r = play(bad, card);
			CHECK(!r.crashed && r.ran == rest);
			CHECK(play(bad, card).crashed);
			r = play(bad, card);
			CHECK(!r.crashed && r.ran == rest && r.leftOut == "D12NetUNet7");

			// The game closes while the driver compiles: no crash, and a retry that was cut short isn't used up
			KernelLatchSession latch{};
			latch.Begin({}, card, false);
			latch.Enter(all[0]);
			latch.CleanExit();
			CHECK(latch.Changed() && latch.Text().empty());
			latch.Begin({ card, { { all[2], false, 2u, 0u } } }, card, false);
			CHECK(latch.Allowed(all[2]) && latch.LeftOut().empty());
			latch.Enter(all[2]);
			CHECK(latch.Text().find(" open 2 1\n") != std::string::npos);
			latch.CleanExit();
			CHECK(latch.Text().find(" off 2 0\n") != std::string::npos);
			// Two contexts at the same kernel: it's done when both are
			latch.Begin({}, card, false);
			latch.Enter(all[0]);
			latch.Enter(all[0]);
			latch.Leave(all[0]);
			CHECK(latch.Text().find(" open ") != std::string::npos);
			latch.Leave(all[0]);
			latch.Leave(all[0]);
			CHECK(latch.Text().empty());
			// The menu's Retry
			latch.Begin({ card, { { all[1], false, 0u, 1u } } }, card, false);
			CHECK(!latch.Allowed(all[1]) && !latch.Changed());
			latch.Reset();
			CHECK(latch.Allowed(all[1]) && latch.Changed() && latch.Text().empty());
			// Without a card that is known nothing is written, and names that wouldn't come back aren't either
			latch.Begin({}, {}, false);
			latch.Enter(all[0]);
			CHECK(latch.Text().empty());
			latch.Begin({}, card, false);
			latch.Enter("a b");
			latch.Enter("a\nkernel=b");
			latch.Enter("");
			CHECK(latch.Text().empty() && !latch.Changed());
			// A file that was cut off or changed by hand names its kernels, without a retry
			const std::string head = FormatKernelLatchRecord({ card, {} });
			for (const char* line : { "kernel=K", "kernel=K off", "kernel=K off 2", "kernel=K off 2 -1", "kernel=K off x 0", "kernel=K maybe 2 0", "kernel=K off 2 0 1" })
			{
				const auto rec = ParseKernelLatchRecord(head + line);
				CHECK(rec.key == card && rec.kernels.size() == 1u && rec.kernels[0].name == "K" && rec.kernels[0].retries == kMaxAutoRetries);
				latch.Begin(rec, card, false);
				CHECK(!latch.Allowed("K"));
			}
			CHECK(ParseKernelLatchRecord(head + "kernel=\nkernel= off 2 0\nother=1\n").kernels.empty());
			// The path's own parser takes nothing from it but the key, and the other way round
			CHECK(ParseCrashLatchRecord(FormatKernelLatchRecord({ card, { { "K", true } } })).key == card);
			CHECK(ParseKernelLatchRecord(FormatCrashLatchRecord({ true, card })).kernels.empty());
		}

		// v17r67: LatchTracker lifecycle — arm on 1st active Execute, disarm on 120th, disarm on fallback/clean exit
		{
			LatchTracker t{};
			// Execute with no active feature never arms
			CHECK(t.OnExecute(false, false) == LatchAction::None && !t.armed);
			// 1st active Execute arms
			CHECK(t.OnExecute(true, false) == LatchAction::Arm && t.armed);
			// Executes 2..119 stay armed
			for (uint64_t i = 2; i < xefg_crash_latch::kStableLaunchesThreshold; ++i)
				CHECK(t.OnExecute(true, false) == LatchAction::None && t.armed);
			// Execute 120 disarms permanently
			CHECK(t.OnExecute(true, false) == LatchAction::Disarm && !t.armed && t.disarmedPermanently);
			// Subsequent Executes never re-arm
			CHECK(t.OnExecute(true, false) == LatchAction::None && !t.armed);

			// Fallback immediately disarms an armed latch
			LatchTracker tFb{};
			CHECK(tFb.OnExecute(true, false) == LatchAction::Arm && tFb.armed);
			CHECK(tFb.OnExecute(true, true) == LatchAction::Disarm && !tFb.armed && tFb.disarmedPermanently);
			CHECK(tFb.OnExecute(true, false) == LatchAction::None && !tFb.armed);

			// Clean exit disarms an armed latch, and is a no-op if never armed
			LatchTracker tExit{};
			CHECK(tExit.OnCleanExit() == LatchAction::None);
			LatchTracker tExit2{};
			CHECK(tExit2.OnExecute(true, false) == LatchAction::Arm);
			CHECK(tExit2.OnCleanExit() == LatchAction::Disarm && !tExit2.armed);
		}

		// v17r67: Execute error / ExecuteGuard exception fallback decisions
		{
			const auto ok = EvaluateExecuteFallback(true, false, false);
			CHECK(!ok.shouldFallBack);
			const auto err = EvaluateExecuteFallback(true, true, false);
			CHECK(err.shouldFallBack && std::string(err.reason) == "execute_error");
			const auto exc = EvaluateExecuteFallback(true, false, true);
			CHECK(exc.shouldFallBack && std::string(exc.reason) == "execute_exception");
			const auto both = EvaluateExecuteFallback(true, true, true);
			CHECK(both.shouldFallBack && std::string(both.reason) == "execute_exception");
			// Inactive DP4A Performance never triggers DP4A Performance fallback
			CHECK(!EvaluateExecuteFallback(false, true, true).shouldFallBack);
		}

		// v17r67: auto_path "was" accurately reflects prior path, and state/hint formatters match spec
		CHECK(FormatAutoPathLog(kPathXmxNative) == "\"rdna2\":\"dp4a_performance\",\"was\":\"xmx_native\"");
		CHECK(FormatAutoPathLog(kPathWmma) == "\"rdna2\":\"dp4a_performance\",\"was\":\"wmma\"");
		CHECK(FormatAutoPathLog(kPathXmxPort) == "\"rdna2\":\"dp4a_performance\",\"was\":\"xmx_port\"");
		CHECK(FormatDp4aPerfStateLog("fell_back", "execute_error") == "\"state\":\"fell_back\",\"reason\":\"execute_error\"");
		CHECK(FormatDp4aPerfStateLog("latched_off", "previous_session_crashed") == "\"state\":\"latched_off\",\"reason\":\"previous_session_crashed\"");
		CHECK(FormatDegradedMenuHint(true, false, "").find("XEFG_DP4A_PERFORMANCE_FORCE=1") != std::string::npos);
		CHECK(FormatDegradedMenuHint(false, true, "execute_error").find("execute_error") != std::string::npos);
		CHECK(FormatDegradedMenuHint(false, false, "").empty());

		// v17r107: explicit latched/fell-back Network path log formatter & in-menu Retry button visibility
		CHECK(FormatNetworkPathLogName("DP4A Performance", kPathDp4aPerformance, true, false) ==
			"DP4A Performance (latched -> Fallback (DP4a))");
		CHECK(FormatNetworkPathLogName("DP4A Performance", kPathDp4aPerformance, false, true) ==
			"DP4A Performance (fell back -> Fallback (DP4a))");
		CHECK(FormatNetworkPathLogName("DP4A Performance", kPathDp4aPerformance, true, true) ==
			"DP4A Performance (latched -> Fallback (DP4a))");
		CHECK(FormatNetworkPathLogName("DP4A Performance", kPathDp4aPerformance, false, false) ==
			"DP4A Performance");
		CHECK(FormatNetworkPathLogName("Fallback (DP4a)", kPathFallback, true, true) ==
			"Fallback (DP4a)");
		CHECK(ShouldShowRetryButton(kPathDp4aPerformance, true, false));
		CHECK(ShouldShowRetryButton(kPathDp4aPerformance, false, true));
		CHECK(!ShouldShowRetryButton(kPathDp4aPerformance, false, false));
		CHECK(!ShouldShowRetryButton(kPathFallback, true, true));
	}

	// v17r68a: vkd3d-proton D3D12-to-Vulkan interop gate & frame-pair side-switch policy
	{
		using namespace Vkd3dInteropPolicy;

		// Env disable parsing (both XEFG_VKD3D_INTEROP and DLSSG_TO_XEFG_VKD3D_INTEROP)
		CHECK(IsDisabledEnvValue(L"0") && IsDisabledEnvValue(L" off ") && IsDisabledEnvValue(L"false") && IsDisabledEnvValue(L"NO"));
		CHECK(!IsDisabledEnvValue(L"1") && !IsDisabledEnvValue(L"true") && !IsDisabledEnvValue(L""));
		CHECK(IsDisabledEnvValueAscii("0") && IsDisabledEnvValueAscii("OFF") && !IsDisabledEnvValueAscii("1"));
		CHECK(ResolveEnvDisabled(true, false) && ResolveEnvDisabled(false, true) && !ResolveEnvDisabled(false, false));

		// Baseline valid Model-16 WMMA vkd3d-proton device with full coopmat features
		EnableInput base{};
		base.hasInteropInterface = true;
		base.hasVulkanEntryPoint = true;
		base.hasVulkanHandles = true;
		base.coopMatrixFeature = true;
		base.coopMatrixCoordsFeature = true;
		base.subgroupSizeControl = true;
		base.computeFullSubgroups = true;
		base.hardwareCoopMatSupported = true;
		base.effectivePath = kPathWmma;
		base.model = kMfgModel;
		{
			const auto d = EvaluateEnable(base);
			CHECK(d.enabled && !d.radvOverride && d.reason == EnableReason::Ok);
		}

		// Every individual blocking condition
		{
			auto t = base; t.envDisabled = true;
			const auto d = EvaluateEnable(t);
			CHECK(!d.enabled && d.reason == EnableReason::EnvDisabled);
		}
		{
			auto t = base; t.hasInteropInterface = false;
			CHECK(!EvaluateEnable(t).enabled && EvaluateEnable(t).reason == EnableReason::NoInteropInterface);
		}
		{
			auto t = base; t.hasVulkanEntryPoint = false;
			CHECK(!EvaluateEnable(t).enabled && EvaluateEnable(t).reason == EnableReason::NoVulkanEntryPoint);
		}
		{
			auto t = base; t.hasVulkanHandles = false;
			CHECK(!EvaluateEnable(t).enabled && EvaluateEnable(t).reason == EnableReason::NoVulkanHandles);
		}
		// DP4A Performance and Fallback MUST stay on D3D12 (never routed to coopmat interop)
		{
			auto t = base; t.effectivePath = kPathDp4aPerformance;
			CHECK(!EvaluateEnable(t).enabled && EvaluateEnable(t).reason == EnableReason::NonWmmaPath);
		}
		{
			auto t = base; t.effectivePath = kPathFallback;
			CHECK(!EvaluateEnable(t).enabled && EvaluateEnable(t).reason == EnableReason::NonWmmaPath);
		}
		{
			auto t = base; t.model = kDp4aModel;
			CHECK(!EvaluateEnable(t).enabled && EvaluateEnable(t).reason == EnableReason::NonModel16);
		}
		{
			auto t = base; t.hardwareCoopMatSupported = false; t.isMesaRadv = true;
			CHECK(!EvaluateEnable(t).enabled && EvaluateEnable(t).reason == EnableReason::NoCoopMatHardware);
		}

		// Missing device feature bits: non-RADV falls back to legacy bridge; Mesa RADV overrides cleanly
		{
			auto t = base;
			t.coopMatrixFeature = false;
			t.subgroupSizeControl = false;
			t.computeFullSubgroups = false;
			t.isMesaRadv = false;
			const auto dNonRadv = EvaluateEnable(t);
			CHECK(!dNonRadv.enabled && !dNonRadv.radvOverride && dNonRadv.reason == EnableReason::NoCoopMatDeviceFeatures);

			t.isMesaRadv = true;
			const auto dRadv = EvaluateEnable(t);
			CHECK(dRadv.enabled && dRadv.radvOverride && dRadv.reason == EnableReason::OkRadvOverride);
		}

		// Frame-pair boundary switching (switches ONLY when multiFrameIndex <= 1)
		{
			const auto stay = EvaluateSideSwitch({ false, false, 1u });
			CHECK(!stay.shouldSwitch && !stay.targetOnVulkan);

			const auto deferMidPair = EvaluateSideSwitch({ false, true, 2u });
			CHECK(!deferMidPair.shouldSwitch && !deferMidPair.targetOnVulkan);

			const auto deferFrame3 = EvaluateSideSwitch({ true, false, 3u });
			CHECK(!deferFrame3.shouldSwitch && deferFrame3.targetOnVulkan);

			const auto toVk = EvaluateSideSwitch({ false, true, 1u });
			CHECK(toVk.shouldSwitch && toVk.targetOnVulkan && std::string(toVk.movedLabel) == "vulkan");

			const auto toD3d = EvaluateSideSwitch({ true, false, 0u });
			CHECK(toD3d.shouldSwitch && !toD3d.targetOnVulkan && std::string(toD3d.movedLabel) == "d3d12");

			CHECK(FormatMovedLog(true) == "\"moved\":\"vulkan\"");
			CHECK(FormatMovedLog(false) == "\"moved\":\"d3d12\"");
			CHECK(FormatGateLog(EnableReason::OkRadvOverride, false, false, false, true, false) ==
				"\"interop\":\"radv_feature_override\",\"matrices\":false,\"coords\":false,\"subgroups\":false,\"radv\":true,\"descriptor_heap\":false");
			CHECK(FormatGateLog(EnableReason::Ok, true, true, true, true, true) ==
				"\"interop\":\"enabled\",\"matrices\":true,\"coords\":true,\"subgroups\":true,\"radv\":true,\"descriptor_heap\":true");
		}

		// Which vkd3d-proton binds the game's heaps by VK_EXT_descriptor_heap
		{
			const char* before[] = { "VK_KHR_push_descriptor", nullptr, "VK_EXT_descriptor_buffer" };
			const char* after[] = { "VK_KHR_push_descriptor", "VK_EXT_descriptor_heap" };
			CHECK(!UsesDescriptorHeap(before, 3u) && UsesDescriptorHeap(after, 2u));
			CHECK(!UsesDescriptorHeap(after, 1u) && !UsesDescriptorHeap(nullptr, 2u) && !UsesDescriptorHeap(after, 0u));
		}

		// What the game's heaps are after something was recorded into its command list. The list does what vkd3d-proton 3.2 does (command.c,
		// d3d12_command_list_set_descriptor_heaps: the same heaps as before are taken for bound), and Vulkan what VK_EXT_descriptor_heap says
		{
			struct Heap { uint64_t va; };
			struct List
			{
				uint64_t known = 0u; // vkd3d's: which heap is set
				uint64_t bound = 0u; // Vulkan's: which one the shaders read. 0: none
				int sets = 0;
				bool recording = false;
				bool setWhileRecording = false;
				void SetDescriptorHeaps(uint32_t count, Heap* const* heaps)
				{
					++sets;
					setWhileRecording |= recording;
					const uint64_t before = known;
					if (count)
						known = heaps[0]->va;
					if (known != before)
						bound = known;
				}
				void PushDescriptors() { bound = 0u; }
			};
			struct Interop
			{
				bool works = true;
				int ends = 0;
				long BeginVkCommandBufferInterop(List* list, List** commandBuffer)
				{
					if (!works)
						return -1;
					list->recording = true;
					*commandBuffer = list;
					return 0;
				}
				long EndVkCommandBufferInterop(List* list)
				{
					++ends;
					list->recording = false;
					return 0;
				}
			};
			using Scope = CommandBufferScope<Interop, List, List*, Heap>;
			Heap game{ 0x1000u }, own{ 0x2000u };
			Heap* const games = &game;
			// The bug: without a heap of ours in between, the game's stays unbound
			{
				Interop interop;
				List list;
				list.SetDescriptorHeaps(1u, &games);
				CHECK(list.bound == game.va);
				{
					Scope scope(&interop, &list);
					CHECK(scope.Active() && scope.CommandBuffer() == &list);
					scope.CommandBuffer()->PushDescriptors();
				}
				list.SetDescriptorHeaps(1u, &games);
				CHECK(list.bound == 0u && list.sets == 2);
			}
			// With one: every time, frame after frame, and once for each
			{
				Interop interop;
				List list;
				for (int frame = 0; frame < 3; ++frame)
				{
					list.sets = 0;
					list.SetDescriptorHeaps(1u, &games);
					CHECK(list.bound == game.va);
					{
						Scope scope(&interop, &list);
						scope.SetHeapAtEnd(&own);
						scope.CommandBuffer()->PushDescriptors();
						CHECK(list.sets == 1);
						scope.End();
						CHECK(list.sets == 2 && list.known == own.va && !scope.Active() && !scope.CommandBuffer());
						scope.End();
					}
					CHECK(list.sets == 2 && interop.ends == frame + 1);
					list.SetDescriptorHeaps(1u, &games);
					CHECK(list.bound == game.va);
				}
				CHECK(!list.setWhileRecording);
			}
			// Nothing was recorded: nothing is set
			{
				Interop interop;
				interop.works = false;
				List list;
				{
					Scope scope(&interop, &list);
					scope.SetHeapAtEnd(&own);
					CHECK(!scope.Active());
				}
				Scope none(nullptr, &list), nowhere(&interop, nullptr);
				CHECK(!none.Active() && !nowhere.Active() && list.sets == 0 && interop.ends == 0);
			}
		}

		// v17r68b: Runtime fallback policy (immediate on begin/wrap/recording failure; 3 consecutive on execute failure)
		{
			RuntimeFallbackState st{};
			const auto dBegin = EvaluateRuntimeFallback(st, { true, false, false, false });
			CHECK(dBegin.fellBack && dBegin.justFellBack && dBegin.reason == FallbackReason::BeginInteropFailed);
			CHECK(FormatFallbackLog(dBegin.reason, dBegin.consecutiveExecuteErrors) ==
				"\"state\":\"fell_back\",\"reason\":\"begin_interop_failed\"");
			// Subsequent calls do not re-trigger justFellBack
			const auto dAgain = EvaluateRuntimeFallback(st, { false, false, false, false });
			CHECK(dAgain.fellBack && !dAgain.justFellBack && dAgain.reason == FallbackReason::BeginInteropFailed);
		}
		{
			RuntimeFallbackState st{};
			const auto dWrap = EvaluateRuntimeFallback(st, { false, true, false, false });
			CHECK(dWrap.fellBack && dWrap.justFellBack && dWrap.reason == FallbackReason::WrapResourceFailed);
			CHECK(FormatFallbackLog(dWrap.reason, dWrap.consecutiveExecuteErrors) ==
				"\"state\":\"fell_back\",\"reason\":\"wrap_resource_failed\"");
		}
		{
			RuntimeFallbackState st{};
			const auto dRec = EvaluateRuntimeFallback(st, { false, false, true, false });
			CHECK(dRec.fellBack && dRec.justFellBack && dRec.reason == FallbackReason::RecordingFailed);
		}
		{
			RuntimeFallbackState st{};
			// 2 consecutive execute errors do NOT fall back, and a success resets the counter
			const auto e1 = EvaluateRuntimeFallback(st, { false, false, false, true });
			CHECK(!e1.fellBack && !e1.justFellBack && e1.consecutiveExecuteErrors == 1u);
			const auto e2 = EvaluateRuntimeFallback(st, { false, false, false, true });
			CHECK(!e2.fellBack && !e2.justFellBack && e2.consecutiveExecuteErrors == 2u);
			const auto ok = EvaluateRuntimeFallback(st, { false, false, false, false });
			CHECK(!ok.fellBack && !ok.justFellBack && ok.consecutiveExecuteErrors == 0u);
			// 3 consecutive execute errors trigger fallback
			CHECK(!EvaluateRuntimeFallback(st, { false, false, false, true }).fellBack);
			CHECK(!EvaluateRuntimeFallback(st, { false, false, false, true }).fellBack);
			const auto e3 = EvaluateRuntimeFallback(st, { false, false, false, true });
			CHECK(e3.fellBack && e3.justFellBack && e3.reason == FallbackReason::ConsecutiveExecuteErrors &&
				e3.consecutiveExecuteErrors == kMaxConsecutiveExecuteErrors);
			CHECK(FormatFallbackLog(e3.reason, e3.consecutiveExecuteErrors) ==
				"\"state\":\"fell_back\",\"reason\":\"consecutive_execute_errors\",\"consecutive_errors\":3");
		}

		// v17r68b: Windows TDR registry diagnostic helper
		{
			CHECK(FormatTdrLog(-1, -1, -1) == "tdr \"level\":-1,\"delay\":-1,\"ddi_delay\":-1");
			CHECK(FormatTdrLog(3, 10, 5) == "tdr \"level\":3,\"delay\":10,\"ddi_delay\":5");
			CHECK(DescribeTdrLevelWarning(-1) == nullptr);
			CHECK(DescribeTdrLevelWarning(2) == nullptr);
			CHECK(DescribeTdrLevelWarning(3) == nullptr);
			CHECK(DescribeTdrLevelWarning(0) != nullptr);
			CHECK(DescribeTdrLevelWarning(1) != nullptr);
		}

		// v17r69: everHealthy HUD overlay time-based protection (51%/99% menu for 20s stays on T1; 35s escalates; !everHealthy unchanged)
		{
			HudTier::Inputs in{};
			in.mode = HudTier::Mode::Auto;
			in.hudlessUiEnabled = true;
			in.hasGameHudless = true;
			in.hudlessStructurallyValid = true;
			in.gpuComputeAvailable = true;
			in.toneMapMatchAvailable = true;

			// Menu 51% and 99% lasting 20s after everHealthy_ must stay in overlay without tier change.
			for (float menuDiff : { 0.51f, 0.99f })
			{
				HudTier::StateMachine sm;
				for (uint64_t i = 0; i < 4; ++i)
					sm.FeedHudDiffFraction(0.03f, false, false, 1000ull + i * 250ull);
				CHECK(sm.EverHealthy());
				CHECK(!sm.IsInOverlay());

				for (uint64_t t = 0; t <= 20000ull; t += 1000ull)
					sm.FeedHudDiffFraction(menuDiff, false, false, 5000ull + t);
				CHECK(sm.IsInOverlay());
				CHECK(!sm.IsGpuMarkedBroken());
				CHECK(sm.Evaluate(in).activeTier == HudTier::ActiveTier::Tier1Native);

				// Returning to gameplay exits overlay cleanly after kOverlayExitConfirmFrames healthy samples.
				sm.FeedHudDiffFraction(0.03f, false, false, 26000ull);
				sm.FeedHudDiffFraction(0.03f, false, false, 26250ull);
				CHECK(sm.IsInOverlay());
				sm.FeedHudDiffFraction(0.03f, false, false, 26500ull);
				CHECK(!sm.IsInOverlay());
				CHECK(!sm.IsGpuMarkedBroken());
				CHECK(sm.Evaluate(in).activeTier == HudTier::ActiveTier::Tier1Native);
			}

			// Continuous high diff lasting 35s after everHealthy_ escalates to Tier 3.
			{
				HudTier::StateMachine sm;
				for (uint64_t i = 0; i < 4; ++i)
					sm.FeedHudDiffFraction(0.03f, false, false, 1000ull + i * 250ull);
				CHECK(sm.EverHealthy());

				for (uint64_t t = 0; t <= 25000ull; t += 5000ull)
					sm.FeedHudDiffFraction(0.55f, false, false, 10000ull + t);
				CHECK(sm.IsInOverlay());
				CHECK(!sm.IsGpuMarkedBroken());
				CHECK(sm.Evaluate(in).activeTier == HudTier::ActiveTier::Tier1Native);

				sm.FeedHudDiffFraction(0.55f, false, false, 45000ull); // +35s
				CHECK(!sm.IsInOverlay());
				CHECK(sm.IsGpuMarkedBroken());
				CHECK(sm.Evaluate(in).activeTier == HudTier::ActiveTier::Tier3Hybrid);
			}

			// Without everHealthy_, broken HUDLess still escalates after kBrokenConfirmFrames (6 samples).
			{
				HudTier::StateMachine sm;
				CHECK(!sm.EverHealthy());
				for (uint64_t i = 0; i < 5; ++i)
					sm.FeedHudDiffFraction(0.55f, false, false, 1000ull + i * 100ull);
				CHECK(!sm.IsGpuMarkedBroken());
				CHECK(!sm.IsInOverlay());
				sm.FeedHudDiffFraction(0.55f, false, false, 1600ull);
				CHECK(sm.IsGpuMarkedBroken());
				CHECK(sm.Evaluate(in).activeTier == HudTier::ActiveTier::Tier3Hybrid);
			}
		}
	}

	// ---- v17r72: D3D12 DotProduct NetworkPort gate, per-part failure isolation & log format ----
	{
		using namespace xefg_dp4a_perf;

		// PortDot.h struct layout assertions (must match upstream PortDotDxil.h)
		CHECK(sizeof(PortDotConv) == 40u);
		CHECK(sizeof(PortUNetDotVariant) == 48u);

		// Activation gate: active ONLY on DP4A Performance + Model 18 + D3D12 + RDNA 2 DotProducts preferred
		DotPortGateInput base{};
		base.effectivePath = kPathDp4aPerformance;
		base.model = kDp4aModel;
		base.isD3D12 = true;
		base.dotProductsPreferred = true;
		base.degradedToFallback = false;
		base.wholePathEnvDisabled = false;
		base.portEnvDisabled = false;

		{
			const auto d = ResolveDotPortGate(base);
			CHECK(d.active);
			CHECK(std::string_view(d.reason) == "rdna2_dot_preferred");
		}

		// v17r99: Upstream-aligned DotSupportLevel (None / Usable / Preferred) + env rules
		{
			DotSupportInput rdna2{};
			rdna2.hasDevice = true;
			rdna2.isRdna2 = true;
			rdna2.archName = "rdna2";
			rdna2.deviceId = 0x73DFu;
			rdna2.sm66 = true;
			rdna2.waveOps = true;
			rdna2.waveMin = 32u;
			rdna2.waveMax = 64u;

			DotSupportInput nvidia{};
			nvidia.hasDevice = true;
			nvidia.isRdna2 = false;
			nvidia.archName = "other";
			nvidia.deviceId = 0x1B80u;
			nvidia.sm66 = true;
			nvidia.waveOps = true;
			nvidia.waveMin = 32u;
			nvidia.waveMax = 32u;

			// RDNA 2 default -> Preferred, wave 32
			auto s = ResolveDotSupport(rdna2);
			CHECK(s.level == DotSupportLevel::Preferred && s.waveSize == 32u && !s.envInvalid && s.envSource == nullptr);
			CHECK(std::string_view(s.reason) == "rdna2_default");
			CHECK(FormatDotPortSupportLog(s) == "\"level\":\"preferred\",\"arch\":\"rdna2\",\"device_hex\":\"0x73DF\",\"wave\":32,\"reason\":\"rdna2_default\"");

			// RDNA 2 with wave=64 override
			{
				auto in = rdna2;
				in.waveEnv = "64";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Preferred && s.waveSize == 64u);
			}
			// Wave 64-only GPU selects 64 and ignores "32"
			{
				auto in = rdna2;
				in.waveMin = 64u;
				in.waveMax = 64u;
				in.waveEnv = "32";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Preferred && s.waveSize == 64u);
			}
			// NVIDIA wave32-only GPU defaults to Usable (gate stays OFF), ignores wave="64"
			{
				auto in = nvidia;
				in.waveEnv = "64";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Usable && s.waveSize == 32u && !s.envInvalid && s.envSource == nullptr);
				CHECK(std::string_view(s.reason) == "sm66_usable");
				CHECK(FormatDotPortSupportLog(s) == "\"level\":\"usable\",\"arch\":\"other\",\"device_hex\":\"0x1B80\",\"wave\":32,\"reason\":\"sm66_usable\"");
			}
			// Opt-in on NVIDIA via XEFG_DOT_PORT=1 or DLSSG_TO_XEFG_DOT=1 / "yes" -> Preferred
			for (const char* onVal : { "1", "on", "true", "yes" })
			{
				auto in = nvidia;
				in.primaryEnv = onVal;
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Preferred && s.waveSize == 32u && !s.envInvalid && std::string_view(s.envSource) == "XEFG_DOT_PORT");
			}
			for (const char* onVal : { "1", "yes", "true" })
			{
				auto in = nvidia;
				in.aliasEnv = onVal;
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Preferred && s.waveSize == 32u && !s.envInvalid && std::string_view(s.envSource) == "DLSSG_TO_XEFG_DOT");
			}
			// Disable even on RDNA 2 via XEFG_DOT_PORT=0 or DLSSG_TO_XEFG_DOT=0 -> None
			{
				auto in = rdna2;
				in.primaryEnv = "0";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::None && !s.envInvalid && std::string_view(s.envSource) == "XEFG_DOT_PORT");
				CHECK(std::string_view(s.reason) == "env_disabled");
			}
			{
				auto in = rdna2;
				in.aliasEnv = "0";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::None && !s.envInvalid && std::string_view(s.envSource) == "DLSSG_TO_XEFG_DOT");
			}
			// Precedence: XEFG_DOT_PORT wins over opposite DLSSG_TO_XEFG_DOT
			{
				auto in = rdna2;
				in.primaryEnv = "0";
				in.aliasEnv = "1";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::None && std::string_view(s.envSource) == "XEFG_DOT_PORT");
			}
			{
				auto in = nvidia;
				in.primaryEnv = "1";
				in.aliasEnv = "0";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Preferred && std::string_view(s.envSource) == "XEFG_DOT_PORT");
			}
			// Empty / whitespace treated as unset
			{
				auto in = nvidia;
				in.aliasEnv = "";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Usable && !s.envInvalid && s.envSource == nullptr);
			}
			{
				auto in = nvidia;
				in.primaryEnv = "  \t ";
				in.aliasEnv = "1";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Preferred && !s.envInvalid && std::string_view(s.envSource) == "DLSSG_TO_XEFG_DOT");
			}
			// Invalid XEFG_DOT_PORT blocks alias and reports envInvalid
			{
				auto in = nvidia;
				in.primaryEnv = "bogus";
				in.aliasEnv = "1";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Usable && s.envInvalid && std::string_view(s.envSource) == "XEFG_DOT_PORT");
				CHECK(FormatDotPortSupportLog(s).find("\"invalid\":true") != std::string::npos);
			}
			{
				auto in = rdna2;
				in.primaryEnv = "2";
				in.aliasEnv = "0";
				s = ResolveDotSupport(in);
				CHECK(s.level == DotSupportLevel::Preferred && s.envInvalid && std::string_view(s.envSource) == "XEFG_DOT_PORT");
			}
			// Hardware rejections: no device, no SM 6.6, no WaveOps, unsupported wave size
			{
				auto in = rdna2;
				in.hasDevice = false;
				CHECK(ResolveDotSupport(in).level == DotSupportLevel::None);
			}
			{
				auto in = rdna2;
				in.sm66 = false;
				CHECK(ResolveDotSupport(in).level == DotSupportLevel::None);
			}
			{
				auto in = rdna2;
				in.waveOps = false;
				CHECK(ResolveDotSupport(in).level == DotSupportLevel::None);
			}
			{
				auto in = rdna2;
				in.waveMin = 16u;
				in.waveMax = 16u;
				CHECK(ResolveDotSupport(in).level == DotSupportLevel::None);
			}
		}
		{
			auto in = base; in.effectivePath = kPathFallback;
			const auto d = ResolveDotPortGate(in);
			CHECK(!d.active);
			CHECK(std::string_view(d.reason) == "other_path");
		}
		{
			auto in = base; in.effectivePath = kPathWmma;
			CHECK(!ResolveDotPortGate(in).active);
		}
		{
			auto in = base; in.model = 16;
			const auto d = ResolveDotPortGate(in);
			CHECK(!d.active);
			CHECK(std::string_view(d.reason) == "other_model");
		}
		{
			auto in = base; in.isD3D12 = false;
			const auto d = ResolveDotPortGate(in);
			CHECK(!d.active);
			CHECK(std::string_view(d.reason) == "non_d3d12");
		}
		{
			auto in = base; in.dotProductsPreferred = false;
			const auto d = ResolveDotPortGate(in);
			CHECK(!d.active);
			CHECK(std::string_view(d.reason) == "dot_not_preferred");
		}
		{
			auto in = base; in.degradedToFallback = true;
			const auto d = ResolveDotPortGate(in);
			CHECK(!d.active);
			CHECK(std::string_view(d.reason) == "degraded");
		}
		{
			auto in = base; in.wholePathEnvDisabled = true;
			const auto d = ResolveDotPortGate(in);
			CHECK(!d.active);
			CHECK(std::string_view(d.reason) == "env_disabled");
		}
		{
			auto in = base; in.portEnvDisabled = true;
			const auto d = ResolveDotPortGate(in);
			CHECK(!d.active);
			CHECK(std::string_view(d.reason) == "port_env_disabled");
		}

		// No memory: what lacks it waits two seconds each time, and the log says so once
		{
			MemoryRetry memory;
			CHECK(!memory.Waits(0u) && !memory.Worked());
			CHECK(memory.Lacked(1000u) && memory.Waits(1000u) && memory.Waits(2999u) && !memory.Waits(3000u));
			CHECK(!memory.Lacked(3000u) && memory.Waits(4999u) && !memory.Waits(5000u));
			CHECK(memory.Worked() && !memory.Worked() && !memory.Waits(3001u));
			CHECK(memory.Lacked(0u) && memory.Waits(1u));
		}

		// Per-part kernel creation failure isolation (failing one part keeps others active)
		{
			uint8_t failedMask = 0u;
			CHECK(CountActiveDotPortParts(failedMask) == 3u);
			CHECK(std::string_view(DotPortPartName(kDotPortPartCoarse)) == "coarse");
			CHECK(std::string_view(DotPortPartName(kDotPortPartRefine)) == "refine");
			CHECK(std::string_view(DotPortPartName(kDotPortPartUNet)) == "unet");

			// UNet kernel failure only disables UNet; coarse & refine stay active (2/3)
			const uint8_t newly1 = ApplyDotPortKernelFailure(failedMask, 1u << kDotPortPartUNet);
			CHECK(newly1 == (1u << kDotPortPartUNet));
			CHECK(CountActiveDotPortParts(failedMask) == 2u);

			// Repeating the same failure reports 0 newly failed bits (one-shot log)
			CHECK(ApplyDotPortKernelFailure(failedMask, 1u << kDotPortPartUNet) == 0u);
			CHECK(CountActiveDotPortParts(failedMask) == 2u);

			// Shared kernel failure across coarse + refine disables both remaining parts -> 0/3
			const uint8_t newly2 = ApplyDotPortKernelFailure(
				failedMask, (1u << kDotPortPartCoarse) | (1u << kDotPortPartRefine));
			CHECK(newly2 == ((1u << kDotPortPartCoarse) | (1u << kDotPortPartRefine)));
			CHECK(CountActiveDotPortParts(failedMask) == 0u);
		}

		// Structured log formatting
		{
			const auto noPort = FormatDp4aPerfLogFields(true, true, true);
			CHECK(noPort.find("\"port\"") == std::string::npos);

			const auto withPort3 = FormatDp4aPerfLogFields(true, true, true, true, 3u);
			CHECK(withPort3.find("\"matrix\":\"off\"") != std::string::npos);
			CHECK(withPort3.find("\"port\":\"dot\",\"parts\":\"3/3\"") != std::string::npos);

			const auto withPort2 = FormatDp4aPerfLogFields(true, true, false, true, 2u);
			CHECK(withPort2.find("\"port\":\"dot\",\"parts\":\"2/3\"") != std::string::npos);

			// Clamps >3 to 3/3
			CHECK(FormatDp4aDotPortFields(9u) == "\"port\":\"dot\",\"parts\":\"3/3\"");
		}
	}

	// ---- v17r75: XeFG host auto-attach EAT policy, stub-page selection, export validation & rollback ----
	{
		using namespace XeFgHost;

		// 1. SelectAutoAttachDecision matrix
		{
			HostAutoAttachInput in{};
			in.userMode = HostMode::Auto;
			in.knownBuild = true;

			auto d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::AttachAutoDetour);
			CHECK(std::string(d.attach) == "auto_detour" && std::string(d.reason) == "ok");

			// Explicit On also attaches
			in.userMode = HostMode::On;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::AttachAutoDetour && std::string(d.attach) == "auto_detour");

			// User Off skips unless envForceOn overrides
			in.userMode = HostMode::Off;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.attach) == "skipped" && std::string(d.reason) == "user_disabled");

			in.envForceOn = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::AttachAutoDetour && std::string(d.attach) == "auto_detour");

			// XEFG_HOST=0 always wins over On/envForceOn
			in.envForceOff = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.reason) == "env_disabled");
			in.envForceOff = false;
			in.envForceOn = false;
			in.userMode = HostMode::Auto;

			// Intel-only GPU skips; hybrid (allAdaptersIntel=false) attaches
			in.allAdaptersIntel = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.reason) == "intel_only");
			in.allAdaptersIntel = false;

			// Foreign FG mod yields
			in.hasForeignMod = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.reason) == "foreign_mod");
			in.hasForeignMod = false;

			// Unknown build rejected
			in.knownBuild = false;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.reason) == "unknown_build");
			in.knownBuild = true;

			// igxess_fg.dll rejected even if knownBuild were set
			in.isIgxessFg = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.reason) == "igxess_fg");
			in.isIgxessFg = false;

			// Already in proxy mode (XeFGPath=<mod dll>) reports proxy and does not double-attach
			in.isProxyMode = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.attach) == "proxy" && std::string(d.reason) == "proxy_active");
			in.isProxyMode = false;

			// Already attached does not attach twice
			in.alreadyAttached = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.reason) == "already_attached");
			in.alreadyAttached = false;

			// Poisoned permanently skips
			in.poisoned = true;
			d = SelectAutoAttachDecision(in);
			CHECK(d.outcome == AutoAttachOutcome::Skip && std::string(d.reason) == "poisoned");
		}

		// 2. EAT stub-page address selection (64 KiB aligned, above base+SizeOfImage, within +4 GiB RVA)
		{
			constexpr uint64_t kBase = 0x00007FF800000000ull;
			constexpr uint32_t kImageSize = 0x015ED000u; // 1.3.1.78
			constexpr uint32_t kPageSize = 4096u;
			const uint64_t expectedFirst = AlignUp64(kBase + kImageSize, kEatStubAllocGranularity);
			CHECK(expectedFirst == kBase + 0x015F0000ull);
			CHECK(IsValidEatStubPageAddress(kBase, kImageSize, expectedFirst, kPageSize));

			// Reject below base, inside image, or unaligned
			CHECK(!IsValidEatStubPageAddress(kBase, kImageSize, kBase, kPageSize));
			CHECK(!IsValidEatStubPageAddress(kBase, kImageSize, kBase + 0x01000000ull, kPageSize));
			CHECK(!IsValidEatStubPageAddress(kBase, kImageSize, expectedFirst + 0x1000ull, kPageSize));

			// Reject 32-bit RVA overflow: (cand - base) + pageSize > 0xFFFFFFFF
			CHECK(!IsValidEatStubPageAddress(kBase, kImageSize, kBase + 0xFFFF0000ull, 0x20000u));
			CHECK(IsValidEatStubPageAddress(kBase, kImageSize, kBase + 0xFFFF0000ull, kPageSize));
			CHECK(!IsValidEatStubPageAddress(kBase, kImageSize, kBase + 0x100000000ull, kPageSize));

			// Skips first 3 occupied 64 KiB slots and selects slot 3
			int probes = 0;
			const uint64_t picked = SelectEatStubPageAddress(kBase, kImageSize, kPageSize, [&](uint64_t cand) noexcept {
				CHECK((cand % kEatStubAllocGranularity) == 0u);
				return (++probes) == 4;
			});
			CHECK(picked == expectedFirst + 3ull * kEatStubAllocGranularity);

			// Exhausting the +4 GiB window returns 0
			const uint64_t none = SelectEatStubPageAddress(kBase, 0xFFFE0000u, kPageSize, [](uint64_t) noexcept {
				return false;
			});
			CHECK(none == 0u);
		}

		// 3. BuildAbsJmpStub encoding
		{
			const uint64_t target = 0x00007FF912345678ull;
			const auto stub = BuildAbsJmpStub(target);
			CHECK(stub[0] == 0xFFu && stub[1] == 0x25u && stub[2] == 0x00u && stub[3] == 0x00u &&
				stub[4] == 0x00u && stub[5] == 0x00u);
			uint64_t decoded = 0;
			std::memcpy(&decoded, stub.data() + 6u, sizeof(decoded));
			CHECK(decoded == target);
			CHECK(stub[14] == 0xCCu && stub[15] == 0xCCu);
		}

		// 4. ValidateEatTargets: valid, missing export, forwarder, out-of-image RVA
		{
			constexpr uint32_t kExpRva = 0x00300000u;
			constexpr uint32_t kExpSize = 0x00002000u;
			constexpr uint32_t kImgSize = 0x015ED000u;

			std::array<EatTargetCheck, 3> okTargets = {{
				{ "xefgSwapChainD3D12CreateContext", true, 0u, 0x00180000u },
				{ "xefgSwapChainDestroy", true, 1u, 0x00181000u },
				{ "xefgSwapChainSetEnabled", true, 2u, 0x00182000u },
			}};
			auto vr = ValidateEatTargets(okTargets, kExpRva, kExpSize, kImgSize);
			CHECK(vr.ok && std::string(vr.reason) == "ok");

			// Missing export rejected
			auto missingTargets = okTargets;
			missingTargets[1].found = false;
			vr = ValidateEatTargets(missingTargets, kExpRva, kExpSize, kImgSize);
			CHECK(!vr.ok && std::string(vr.reason) == "missing_export" &&
				std::string(vr.failedExport) == "xefgSwapChainDestroy");

			// Forwarder RVA inside [kExpRva, kExpRva + kExpSize) rejected
			auto fwdTargets = okTargets;
			fwdTargets[2].rva = kExpRva + 0x100u;
			CHECK(IsExportRvaForwarder(fwdTargets[2].rva, kExpRva, kExpSize));
			vr = ValidateEatTargets(fwdTargets, kExpRva, kExpSize, kImgSize);
			CHECK(!vr.ok && std::string(vr.reason) == "forwarder_export" &&
				std::string(vr.failedExport) == "xefgSwapChainSetEnabled");

			// Out-of-image RVA rejected
			auto oobTargets = okTargets;
			oobTargets[0].rva = kImgSize + 0x10u;
			vr = ValidateEatTargets(oobTargets, kExpRva, kExpSize, kImgSize);
			CHECK(!vr.ok && std::string(vr.reason) == "rva_out_of_image");
		}

		// 5. ApplyEatTransaction: success, failure at hook k -> reverse rollback, rollback failure -> poisoned
		{
			struct FakeEatBackend
			{
				std::array<uint32_t, 5> table = { 0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u };
				int failOnCall = -1;
				int failOnRollbackSlot = -1;
				int calls = 0;
				std::vector<uint32_t> writeOrder;

				bool WriteRva(uint32_t slot, uint32_t rva) noexcept
				{
					++calls;
					writeOrder.push_back(slot);
					if (failOnCall == calls)
						return false;
					if (failOnRollbackSlot >= 0 && static_cast<int>(slot) == failOnRollbackSlot && calls > failOnCall)
						return false;
					table[slot] = rva;
					return true;
				}
			};

			std::array<EatRvaPatch, 5> patches = {{
				{ 0u, 0x1000u, 0x015F0000u, "e0" },
				{ 1u, 0x2000u, 0x015F0010u, "e1" },
				{ 2u, 0x3000u, 0x015F0020u, "e2" },
				{ 3u, 0x4000u, 0x015F0030u, "e3" },
				{ 4u, 0x5000u, 0x015F0040u, "e4" },
			}};

			// Success path
			FakeEatBackend okBe{};
			CHECK(ApplyEatTransaction(patches, okBe) == PatchResult::Success);
			CHECK(okBe.table[0] == 0x015F0000u && okBe.table[4] == 0x015F0040u);

			// Hook k=3 (slot 2, 3rd write) fails -> rolls back slots 2, 1, 0 in reverse order
			FakeEatBackend rbBe{};
			rbBe.failOnCall = 3;
			CHECK(ApplyEatTransaction(patches, rbBe) == PatchResult::RolledBack);
			CHECK(rbBe.table[0] == 0x1000u && rbBe.table[1] == 0x2000u && rbBe.table[2] == 0x3000u &&
				rbBe.table[3] == 0x4000u && rbBe.table[4] == 0x5000u);
			const std::vector<uint32_t> expectedOrder = { 0u, 1u, 2u, 2u, 1u, 0u };
			CHECK(rbBe.writeOrder == expectedOrder);

			// Rollback failure -> Poisoned
			FakeEatBackend poisonBe{};
			poisonBe.failOnCall = 3;
			poisonBe.failOnRollbackSlot = 1;
			CHECK(ApplyEatTransaction(patches, poisonBe) == PatchResult::Poisoned);
		}
	}

	// v17r76: Host-mode padded splat dimensions and action gating
	{
		using namespace XeFgHost;
		using namespace xefg_splat_policy;

		// Output dimension resolution: backBuffer.size preferred; fallback to outputResolution[]
		const auto dBb = ResolveHostOutputDimensions(2560u, 1440u, 1920.0f, 1080.0f);
		CHECK(dBb.width == 2560u && dBb.height == 1440u);

		const auto dFallback = ResolveHostOutputDimensions(0u, 0u, 1920.0f, 1080.0f);
		CHECK(dFallback.width == 1920u && dFallback.height == 1080u);

		const auto dPartialZero = ResolveHostOutputDimensions(1920u, 0u, 2560.0f, 1440.0f);
		CHECK(dPartialZero.width == 2560u && dPartialZero.height == 1440u);

		const auto dNeg = ResolveHostOutputDimensions(0u, 0u, -10.0f, 0.0f);
		CHECK(dNeg.width == 0u && dNeg.height == 0u);

		// ShouldApplyHostPadSplat: AdoptCuda, WmmaD3D12, and None (padSplat-only) follow policyPadSplat;
		// ShareFlows never pads; yielded calls never pad.
		CHECK(ShouldApplyHostPadSplat(HostExecuteKind::AdoptCuda, true, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::AdoptCuda, false, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::AdoptCuda, true, true));

		CHECK(ShouldApplyHostPadSplat(HostExecuteKind::WmmaD3D12, true, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::WmmaD3D12, false, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::WmmaD3D12, true, true));

		CHECK(ShouldApplyHostPadSplat(HostExecuteKind::None, true, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::None, false, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::None, true, true));

		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::ShareFlows, true, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::ShareFlows, false, false));

		// End-to-end policy check with halfInputsRequested=false (host mode)
		const auto hostSmall = ResolveHalfInputsAndPadSplat(
			1920u, 1080u, 1280u, 720u, 1280u, 720u, false, true, SplatPadOverride::Auto);
		CHECK(hostSmall.smallInputs && hostSmall.padSplat && !hostSmall.runHalfInputs);
		CHECK(ShouldApplyHostPadSplat(HostExecuteKind::AdoptCuda, hostSmall.padSplat, false));
		CHECK(ShouldApplyHostPadSplat(HostExecuteKind::None, hostSmall.padSplat, false));
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::ShareFlows, hostSmall.padSplat, false));

		const auto hostNotReady = ResolveHalfInputsAndPadSplat(
			1920u, 1080u, 1280u, 720u, 1280u, 720u, false, false, SplatPadOverride::Auto);
		CHECK(hostNotReady.smallInputs && !hostNotReady.padSplat);
		CHECK(!ShouldApplyHostPadSplat(HostExecuteKind::AdoptCuda, hostNotReady.padSplat, false));

		const auto hostForceOff = ResolveHalfInputsAndPadSplat(
			1920u, 1080u, 1280u, 720u, 1280u, 720u, false, true, SplatPadOverride::ForceOff);
		CHECK(hostForceOff.smallInputs && !hostForceOff.padSplat);

		const auto hostForceOn = ResolveHalfInputsAndPadSplat(
			1920u, 1080u, 1920u, 1080u, 1920u, 1080u, false, true, SplatPadOverride::ForceOn);
		CHECK(!hostForceOn.smallInputs && hostForceOn.padSplat);
		CHECK(ShouldApplyHostPadSplat(HostExecuteKind::None, hostForceOn.padSplat, false));
	}


	// --- v17r80: Inline host attach policy (PreferHostCopy, HostRedirectedEntry, fallback unlock) ---
	{
		using namespace XeFgHost;

		// PreferHostCopy / IsPathInOptiScalerDir
		CHECK(IsPathInOptiScalerDir(L"I:\\Games\\Crimson Desert\\OptiScaler\\libxess_fg.dll"));
		CHECK(IsPathInOptiScalerDir(L"C:/Games/RDR2/optiscaler/libxess_fg.dll"));
		CHECK(!IsPathInOptiScalerDir(L"I:\\Games\\Crimson Desert\\libxess_fg.dll"));
		CHECK(!IsPathInOptiScalerDir(L"C:\\OptiScalerBackup\\libxess_fg.dll"));

		const std::array<HostModuleCandidate, 4> cands = {{
			{ 0x1000u, false, true,  false, true,  true  }, // igxess_fg.dll: never pick
			{ 0x2000u, true,  false, true,  true,  true  }, // self: never pick
			{ 0x3000u, false, false, true,  false, true  }, // game root libxess_fg.dll
			{ 0x4000u, false, false, true,  true,  true  }, // OptiScaler dir libxess_fg.dll: preferred
		}};
		CHECK(SelectPreferredHostModule(cands) == 3);

		const std::array<HostModuleCandidate, 2> gameOnly = {{
			{ 0x1000u, false, true,  false, true,  true  },
			{ 0x3000u, false, false, true,  false, true  },
		}};
		CHECK(SelectPreferredHostModule(gameOnly) == 1);

		const std::array<HostModuleCandidate, 1> noneValid = {{
			{ 0x1000u, true, false, true, true, true },
		}};
		CHECK(SelectPreferredHostModule(noneValid) == -1);

		// HostRedirectedEntry: jmp rel32 (E9)
		constexpr uint64_t optiBase = 0x7FF810000000ull;
		constexpr uint32_t optiSize = 0x200000u;
		constexpr uint64_t entryAddr = 0x7FF820001000ull;
		// Target = 0x7FF810050000 -> disp = 0x7FF810050000 - (0x7FF820001000 + 5) = -0x0FFB1005
		const int32_t rel32ToOpti = static_cast<int32_t>(
			static_cast<int64_t>(optiBase + 0x50000ull) - static_cast<int64_t>(entryAddr + 5u));
		const std::array<uint8_t, 5> jmpRel32 = {
			0xE9u,
			static_cast<uint8_t>(rel32ToOpti & 0xFF),
			static_cast<uint8_t>((rel32ToOpti >> 8) & 0xFF),
			static_cast<uint8_t>((rel32ToOpti >> 16) & 0xFF),
			static_cast<uint8_t>((rel32ToOpti >> 24) & 0xFF),
		};
		const auto decRel32 = DecodeEntryJump(jmpRel32, entryAddr);
		CHECK(decRel32.isJump && !decRel32.isRipIndirect && decRel32.directTarget == optiBase + 0x50000ull);
		CHECK(IsHostRedirectedEntry(jmpRel32, entryAddr, 0u, false, optiBase, optiSize));
		CHECK(!IsHostRedirectedEntry(jmpRel32, entryAddr, 0u, false, 0x7FF830000000ull, optiSize));

		// HostRedirectedEntry: jmp rel8 (EB)
		const uint64_t nearEntry = optiBase - 0x10ull;
		const std::array<uint8_t, 2> jmpRel8 = { 0xEBu, 0x20u }; // target = nearEntry + 2 + 0x20 = optiBase + 0x12
		const auto decRel8 = DecodeEntryJump(jmpRel8, nearEntry);
		CHECK(decRel8.isJump && !decRel8.isRipIndirect && decRel8.directTarget == optiBase + 0x12ull);
		CHECK(IsHostRedirectedEntry(jmpRel8, nearEntry, 0u, false, optiBase, optiSize));

		// HostRedirectedEntry: jmp [rip + disp32] (FF 25)
		const std::array<uint8_t, 6> jmpRip = { 0xFFu, 0x25u, 0x10u, 0x00u, 0x00u, 0x00u };
		const auto decRip = DecodeEntryJump(jmpRip, entryAddr);
		CHECK(decRip.isJump && decRip.isRipIndirect && decRip.indirectSlotAddr == entryAddr + 6u + 0x10u);
		CHECK(IsHostRedirectedEntry(jmpRip, entryAddr, optiBase + 0x1000ull, true, optiBase, optiSize));
		CHECK(!IsHostRedirectedEntry(jmpRip, entryAddr, optiBase + 0x1000ull, false, optiBase, optiSize));
		CHECK(!IsHostRedirectedEntry(jmpRip, entryAddr, 0x7FF890000000ull, true, optiBase, optiSize));

		// HostRedirectedEntry: mov rax, imm64; jmp rax (48 B8 ... FF E0)
		const uint64_t absTarget = optiBase + 0x1234ull;
		std::array<uint8_t, 12> jmpAbsRax = { 0x48u, 0xB8u, 0,0,0,0,0,0,0,0, 0xFFu, 0xE0u };
		for (size_t b = 0; b < 8u; ++b)
			jmpAbsRax[2u + b] = static_cast<uint8_t>((absTarget >> (b * 8u)) & 0xFFu);
		const auto decAbsRax = DecodeEntryJump(jmpAbsRax, entryAddr);
		CHECK(decAbsRax.isJump && !decAbsRax.isRipIndirect && decAbsRax.directTarget == absTarget);
		CHECK(IsHostRedirectedEntry(jmpAbsRax, entryAddr, 0u, false, optiBase, optiSize));

		// Normal function prologue (sub rsp, 28h) -> not redirected
		const std::array<uint8_t, 4> normalPrologue = { 0x48u, 0x83u, 0xECu, 0x28u };
		CHECK(!DecodeEntryJump(normalPrologue, entryAddr).isJump);
		CHECK(!IsHostRedirectedEntry(normalPrologue, entryAddr, 0u, false, optiBase, optiSize));

		// SelectInlineAttachDecision
		const auto inlineOk = SelectInlineAttachDecision({ true, 22u, 2u, 0u, true, false });
		CHECK(inlineOk.outcome == InlineAttachOutcome::InlineActive && std::strcmp(inlineOk.attach, "inline") == 0);

		const auto fallbackOk = SelectInlineAttachDecision({ true, 22u, 2u, 0u, false, true });
		CHECK(fallbackOk.outcome == InlineAttachOutcome::FallbackUnlock &&
			std::strcmp(fallbackOk.attach, "fallback_unlock") == 0 &&
			std::strcmp(fallbackOk.reason, "mh_apply_failed") == 0);

		// One export that could not be hooked: never inline-active on a partial set.
		const auto partial = SelectInlineAttachDecision({ true, 21u, 2u, 1u, true, true });
		CHECK(partial.outcome == InlineAttachOutcome::FallbackUnlock && std::strcmp(partial.reason, "mh_create_failed") == 0);
		const auto allRedirected = SelectInlineAttachDecision({ true, 0u, 24u, 0u, false, false });
		CHECK(allRedirected.outcome == InlineAttachOutcome::Skipped && std::strcmp(allRedirected.reason, "no_hooks") == 0);

		const auto skippedFail = SelectInlineAttachDecision({ false, 0u, 0u, 0u, false, false });
		CHECK(skippedFail.outcome == InlineAttachOutcome::Skipped &&
			std::strcmp(skippedFail.reason, "mh_init_failed") == 0);
	}

	// v17r84: Vulkan GPU profiler enablement and ring-slot math
	{
		using namespace VulkanPolicy;
		CHECK(!ShouldEnableVkGpuProfiler(false, false, false));
		CHECK(!ShouldEnableVkGpuProfiler(false, true, false));
		CHECK(!ShouldEnableVkGpuProfiler(false, false, true));
		CHECK(ShouldEnableVkGpuProfiler(false, true, true));
		CHECK(ShouldEnableVkGpuProfiler(true, false, false));
		CHECK(ShouldEnableVkGpuProfiler(true, true, false));
		CHECK(ShouldEnableVkGpuProfiler(true, false, true));
		CHECK(ShouldEnableVkGpuProfiler(true, true, true));

		// Ring=8, delay=4: seq 0..3 cannot read yet; seq 4..15 wrap cleanly
		for (uint64_t seq = 0; seq < 4; ++seq)
		{
			const auto p = ProfRingSlots(seq, 8u, 4u);
			CHECK(!p.canRead && p.writeSlot == static_cast<uint32_t>(seq));
		}
		const auto p4 = ProfRingSlots(4u, 8u, 4u);
		CHECK(p4.canRead && p4.writeSlot == 4u && p4.readSlot == 0u);
		const auto p7 = ProfRingSlots(7u, 8u, 4u);
		CHECK(p7.canRead && p7.writeSlot == 7u && p7.readSlot == 3u);
		const auto p8 = ProfRingSlots(8u, 8u, 4u);
		CHECK(p8.canRead && p8.writeSlot == 0u && p8.readSlot == 4u);
		const auto p11 = ProfRingSlots(11u, 8u, 4u);
		CHECK(p11.canRead && p11.writeSlot == 3u && p11.readSlot == 7u);
		const auto p12 = ProfRingSlots(12u, 8u, 4u);
		CHECK(p12.canRead && p12.writeSlot == 4u && p12.readSlot == 0u);
		const auto p15 = ProfRingSlots(15u, 8u, 4u);
		CHECK(p15.canRead && p15.writeSlot == 7u && p15.readSlot == 3u);

		// Edge cases: ring=0, delay=0, delay>=ring
		const auto pZero = ProfRingSlots(5u, 0u, 4u);
		CHECK(!pZero.canRead && pZero.writeSlot == 0u && pZero.readSlot == 0u);
		const auto pNoDelay = ProfRingSlots(5u, 8u, 0u);
		CHECK(!pNoDelay.canRead && pNoDelay.writeSlot == 5u);
		const auto pClamp = ProfRingSlots(7u, 8u, 10u);
		CHECK(pClamp.canRead && pClamp.writeSlot == 7u && pClamp.readSlot == 0u);
	}

	// v17r85 Step 0: real DXGI swapchain capture probe classification
	{
		using namespace XeFgHost;
		CHECK(std::strcmp(SwapChainCaptureViaTag(SwapChainCaptureVia::None), "none") == 0);
		CHECK(std::strcmp(SwapChainCaptureViaTag(SwapChainCaptureVia::Hwnd), "hwnd") == 0);
		CHECK(std::strcmp(SwapChainCaptureViaTag(SwapChainCaptureVia::Legacy), "legacy") == 0);

		const auto dNone = ClassifySwapChainProbe({ SwapChainCaptureVia::None, false, false, false });
		CHECK(dNone.outcome == SwapChainProbeOutcome::NotCaptured &&
			std::strcmp(dNone.verdict, "not_captured") == 0 && std::strcmp(dNone.source, "none") == 0);

		const auto dHookReal = ClassifySwapChainProbe({ SwapChainCaptureVia::Hwnd, false, false, true });
		CHECK(dHookReal.outcome == SwapChainProbeOutcome::CapturedReal &&
			std::strcmp(dHookReal.verdict, "captured_real") == 0 && std::strcmp(dHookReal.source, "dxgi_hook") == 0);

		const auto dAppReal = ClassifySwapChainProbe({ SwapChainCaptureVia::None, true, false, true });
		CHECK(dAppReal.outcome == SwapChainProbeOutcome::AppInputReal &&
			std::strcmp(dAppReal.verdict, "app_real") == 0 && std::strcmp(dAppReal.source, "app_input") == 0);

		const auto dProxy = ClassifySwapChainProbe({ SwapChainCaptureVia::Hwnd, true, true, true });
		CHECK(dProxy.outcome == SwapChainProbeOutcome::ProxyCollision &&
			std::strcmp(dProxy.verdict, "proxy_collision") == 0 && std::strcmp(dProxy.source, "dxgi_hook") == 0);

		const auto dNoSc3 = ClassifySwapChainProbe({ SwapChainCaptureVia::Legacy, false, false, false });
		CHECK(dNoSc3.outcome == SwapChainProbeOutcome::NoSwapChain3 &&
			std::strcmp(dNoSc3.verdict, "no_sc3") == 0 && std::strcmp(dNoSc3.source, "dxgi_hook") == 0);
	}

	// v17r87: ParkedContext reuse key matching and drop policy
	{
		ContextReuseKey a{};
		a.devicePtr = 0x1000;
		a.adapterLuid = 0x1403A;
		a.width = 3840;
		a.height = 2160;
		a.format = 24;
		a.initFlags = 1;
		a.uiMode = 4;
		a.maxFrames = 5;
		a.model = 16;
		a.networkPath = ContextReuseNetworkPath::Wmma;
		a.bridgeGeneration = 7;

		ContextReuseKey b = a;
		CHECK(ContextReuseKeyMatches(a, b));

		b.devicePtr = 0;
		CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.adapterLuid = 0x9999; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.width = 2560; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.height = 1440; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.format = 10; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.initFlags = 0; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.settingFlags = kContextReuseUnjitter; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.settingFlags = kContextReuseMvEdgeFix; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.uiMode = 0; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.maxFrames = 3; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.model = 18; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.networkPath = ContextReuseNetworkPath::Cuda; CHECK(!ContextReuseKeyMatches(a, b));
		b = a; b.bridgeGeneration = 8; CHECK(!ContextReuseKeyMatches(a, b));

		CHECK(!ShouldDropParked(1000, 1000, false, false, false));
		CHECK(!ShouldDropParked(10999, 1000, false, false, false));
		CHECK(ShouldDropParked(11000, 1000, false, false, false));
		CHECK(ShouldDropParked(1500, 1000, true, false, false));
		CHECK(ShouldDropParked(1500, 1000, false, true, false));
		CHECK(ShouldDropParked(1500, 1000, false, false, true));
		CHECK(std::strcmp(ContextReuseDropReason(true, false, false, false, false), "shutdown") == 0);
		CHECK(std::strcmp(ContextReuseDropReason(false, true, false, false, false), "device_removed") == 0);
		CHECK(std::strcmp(ContextReuseDropReason(false, false, true, false, false), "vram_guard") == 0);
		CHECK(std::strcmp(ContextReuseDropReason(false, false, false, true, false), "expired") == 0);
		CHECK(std::strcmp(ContextReuseDropReason(false, false, false, false, true), "resize") == 0);
		CHECK(std::strcmp(ContextReuseDropReason(false, false, false, false, false), "key_mismatch") == 0);
	}

	// v17r88: Host-mode HudTier resource assessment and execution plan
	{
		XeFgHost::HostHudResourceInput ri{};
		ri.hasBackbuffer = true;
		ri.bbTexWidth = 2560; ri.bbTexHeight = 1440;
		ri.bbSizeX = 2560; ri.bbSizeY = 1440;
		ri.bbFormat = 24; // R10G10B10A2_UNORM
		ri.hasHudless = true;
		ri.hlTexWidth = 2560; ri.hlTexHeight = 1440;
		ri.hlSizeX = 2560; ri.hlSizeY = 1440;
		ri.hlFormat = 24;
		auto a = XeFgHost::AssessHostHudResources(ri);
		CHECK(a.backbufferFullTexture && a.hasGameHudless && a.hudlessStructurallyValid && !a.hudlessFormatMismatch && a.canSubstituteBackbuffer);

		// Format mismatch (HDR10 backbuffer vs RGBA16F hudless)
		ri.hlFormat = 10;
		a = XeFgHost::AssessHostHudResources(ri);
		CHECK(a.backbufferFullTexture && a.hasGameHudless && !a.hudlessStructurallyValid && a.hudlessFormatMismatch && !a.canSubstituteBackbuffer);

		// Aliased hudless == backbuffer rejected
		ri.hlFormat = 24;
		ri.hudlessAliasedToBackbuffer = true;
		a = XeFgHost::AssessHostHudResources(ri);
		CHECK(a.backbufferFullTexture && a.hasGameHudless && !a.hudlessStructurallyValid && !a.hudlessFormatMismatch);

		// Subrect (non-zero base) rejected
		ri.hudlessAliasedToBackbuffer = false;
		ri.bbBaseX = 16;
		a = XeFgHost::AssessHostHudResources(ri);
		CHECK(!a.backbufferFullTexture);

		// Plan: Mode::Off without splitCompare -> ineligible (zero overhead)
		XeFgHost::HostHudPlanInput pi{};
		pi.modeOff = true;
		pi.backbufferFullTexture = true;
		pi.hasPrevBackbuffer = true;
		pi.hudComputeReady = true;
		pi.hasOutputs = true;
		pi.numInterpolatedFrames = 2;
		pi.uiCompositionEnabled = true;
		auto plan = XeFgHost::PlanHostHudExecute(pi);
		CHECK(!plan.eligible);

		// Plan: Mode::Off with splitCompare -> splitCompare only, no UI patching
		pi.splitCompare = true;
		plan = XeFgHost::PlanHostHudExecute(pi);
		CHECK(plan.eligible && plan.runSplitCompare && !plan.patchDisableNativeUi && !plan.runStaticHudComposite);

		// Plan: Tier 1 Native + DiffGuard on pair start
		pi.modeOff = false;
		pi.splitCompare = false;
		pi.useXeFgNativeUi = true;
		pi.runHudDiffGuard = true;
		plan = XeFgHost::PlanHostHudExecute(pi);
		CHECK(plan.eligible && plan.isPairStart && plan.outFirst == 0 && plan.outCount == 2);
		CHECK(!plan.patchDisableNativeUi && !plan.patchSubstituteBackbufferForHudless && plan.runHudDiffGuard && !plan.runHudDiffComposite);

		// Plan: Tier 1 Overlay -> substitute backbuffer for hudless
		pi.substituteBackbufferForHudless = true;
		pi.canSubstituteBackbuffer = true;
		plan = XeFgHost::PlanHostHudExecute(pi);
		CHECK(plan.eligible && plan.patchSubstituteBackbufferForHudless && !plan.patchDisableNativeUi);

		// Plan: Tier 2 DiffComposite with hudless as scene -> swaps scene & disables native UI
		pi.substituteBackbufferForHudless = false;
		pi.useXeFgNativeUi = false;
		pi.useHudlessAsSceneSource = true;
		pi.canUseHudlessAsScene = true;
		pi.hasCompositeHudless = true;
		pi.runHudDiffComposite = true;
		plan = XeFgHost::PlanHostHudExecute(pi);
		CHECK(plan.eligible && plan.patchUseHudlessAsScene && plan.patchDisableNativeUi && plan.runHudDiffComposite);

		// Plan: Second sub-batch call (firstFrameIndex == 1) skips pair-start work but still runs post composite
		pi.firstFrameIndex = 1;
		pi.paramFrameCount = 1;
		pi.runStaticHudUpdate = true;
		pi.runStaticHudComposite = true;
		plan = XeFgHost::PlanHostHudExecute(pi);
		CHECK(plan.eligible && !plan.isPairStart && plan.outFirst == 1 && plan.outCount == 1);
		CHECK(!plan.runHudDiffGuard && !plan.runStaticHudUpdate && plan.runHudDiffComposite && plan.runStaticHudComposite);

		// Plan: Yielded to foreign mod -> ineligible
		pi.yielded = true;
		plan = XeFgHost::PlanHostHudExecute(pi);
		CHECK(!plan.eligible);
	}

	// v17r89: NVIDIA LinAlg K32 Rtx30/Rtx50 profile selection (GB202 0x2B80-0x2BFF only)
	{
		CHECK(VulkanPolicy::IsNvidiaGb202DeviceId(0x2B80u));
		CHECK(VulkanPolicy::IsNvidiaGb202DeviceId(0x2B85u)); // RTX 5090
		CHECK(VulkanPolicy::IsNvidiaGb202DeviceId(0x2BFFu));
		CHECK(!VulkanPolicy::IsNvidiaGb202DeviceId(0x2B7Fu));
		CHECK(!VulkanPolicy::IsNvidiaGb202DeviceId(0x2C00u));
		CHECK(!VulkanPolicy::IsNvidiaGb202DeviceId(0x2D05u)); // RTX 5060 must stay Rtx30
		CHECK(!VulkanPolicy::IsNvidiaGb202DeviceId(0x2684u)); // RTX 4090
		CHECK(!VulkanPolicy::IsNvidiaGb202DeviceId(0x2208u)); // RTX 3080 Ti

		auto p5090 = VulkanPolicy::SelectNvidiaLinAlgProfile(0x2B85u, VulkanPolicy::NvidiaLinAlgProfileOverride::Auto);
		CHECK(p5090.profile == VulkanPolicy::NvidiaLinAlgProfile::Rtx50);
		CHECK(std::strcmp(p5090.reason, "gb202_auto") == 0);
		CHECK(std::strcmp(VulkanPolicy::NvidiaLinAlgProfileName(p5090.profile), "rtx50") == 0);
		CHECK(std::strcmp(VulkanPolicy::NvidiaLinAlgProfileDir(p5090.profile), "linalg_k32_rtx50") == 0);

		auto p5060 = VulkanPolicy::SelectNvidiaLinAlgProfile(0x2D05u, VulkanPolicy::NvidiaLinAlgProfileOverride::Auto);
		CHECK(p5060.profile == VulkanPolicy::NvidiaLinAlgProfile::Rtx30);
		CHECK(std::strcmp(p5060.reason, "default_rtx30") == 0);
		CHECK(std::strcmp(VulkanPolicy::NvidiaLinAlgProfileName(p5060.profile), "rtx30") == 0);
		CHECK(std::strcmp(VulkanPolicy::NvidiaLinAlgProfileDir(p5060.profile), "linalg_k32") == 0);

		auto pForce30 = VulkanPolicy::SelectNvidiaLinAlgProfile(0x2B85u, VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx30);
		CHECK(pForce30.profile == VulkanPolicy::NvidiaLinAlgProfile::Rtx30 && std::strcmp(pForce30.reason, "env_rtx30") == 0);

		auto pForce50 = VulkanPolicy::SelectNvidiaLinAlgProfile(0x2208u, VulkanPolicy::NvidiaLinAlgProfileOverride::ForceRtx50);
		CHECK(pForce50.profile == VulkanPolicy::NvidiaLinAlgProfile::Rtx50 && std::strcmp(pForce50.reason, "env_rtx50") == 0);
	}

	// v17r92: vkd3d interop GPU profiler policy & 60-real-frame rolling accumulator
	{
		CHECK(!Vkd3dInteropPolicy::ShouldEnableInteropGpuProfiler(false, false, 1.0f, 64u));
		CHECK(!Vkd3dInteropPolicy::ShouldEnableInteropGpuProfiler(true, false, 0.0f, 64u));
		CHECK(!Vkd3dInteropPolicy::ShouldEnableInteropGpuProfiler(true, false, 1.0f, 0u));
		CHECK(Vkd3dInteropPolicy::ShouldEnableInteropGpuProfiler(true, false, 1.0f, 64u));
		CHECK(Vkd3dInteropPolicy::ShouldEnableInteropGpuProfiler(false, true, 1.0f, 64u));

		Vkd3dInteropPolicy::GpuProfilerWindow win{};
		Vkd3dInteropPolicy::GpuProfilerSummary sum{};
		// 16 warmup samples are discarded
		for (uint32_t i = 0; i < 16u; ++i)
			CHECK(!win.FeedSample(2.0, true, 1u, sum));
		// 60 real frames x 2 gen frames each (1.5 ms per gen frame -> 3.0 ms/real frame, 1.5 ms/gen frame)
		win.RecordNotReady();
		win.RecordRingFull();
		for (uint32_t rf = 0; rf < 60u; ++rf)
		{
			CHECK(!win.FeedSample(1.5, true, 1u, sum));
			CHECK(!win.FeedSample(1.5, false, 1u, sum));
		}
		// Emits the completed 60-real-frame (120-gen-frame) window when real frame 61 starts
		CHECK(win.FeedSample(2.0, true, 1u, sum));
		CHECK(sum.realFrames == 60u && sum.genFrames == 120u);
		CHECK(std::fabs(sum.avgRealMs - 3.0) < 1e-6 && std::fabs(sum.avgGenMs - 1.5) < 1e-6);
		CHECK(sum.notReady == 2u && sum.ringFull == 1u);
		// Real frame 61's first sample starts the new window
		CHECK(win.windowRealFrames == 1u && win.windowGenFrames == 1u && win.windowRingFull == 0u);
	}


	// ---- v17r90: built-in AmdLinAlgUnlock (RDNA 3) policy ----
	{
		using namespace AmdLinAlgUnlockPolicy;

		CHECK(IsInstalledAmdUmdPath(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\u0410212.inf_amd64_abc\\B410212\\amdxc64.dll"));
		CHECK(IsInstalledAmdUmdPath(L"C:/WINDOWS/system32/driverstore/filerepository/u0410212/AMDXC64.DLL"));
		CHECK(!IsInstalledAmdUmdPath(L"C:\\Windows\\System32\\amdxc64.dll"));
		CHECK(!IsInstalledAmdUmdPath(L"D:\\Games\\Cyberpunk\\plugins\\amdxc64.dll"));
		CHECK(!IsInstalledAmdUmdPath(L"C:\\Windows\\System32\\DriverStore\\FileRepository\\nv\\nvwgf2umx.dll"));
		CHECK(!IsInstalledAmdUmdPath(L""));

		CHECK(ShouldOverrideLinAlgTierCap(1110, 4u, 0u));
		CHECK(IsAmdSigner("Advanced Micro Devices, Inc."));
		CHECK(IsAmdSigner("ADVANCED MICRO DEVICES INC"));
		CHECK(!IsAmdSigner("Intel Corporation"));
		CHECK(!IsAmdSigner(""));
		{
			TargetChecks t{}; t.hasRdna3 = true; t.x64 = true; t.amdSigned = true;
			CHECK(CheckTarget(t) == UnlockDecision::Proceed);
			TargetChecks n = t; n.hasRdna3 = false; CHECK(CheckTarget(n) == UnlockDecision::NotRdna3);
			n = t; n.hasRdna4 = true; CHECK(CheckTarget(n) == UnlockDecision::NotRdna3);
			// v17r100: Mendocino 0x1506 (Radeon 610M, RDNA 2) must never trigger AmdLinAlgUnlock
			{
				const auto mendocinoArch = VulkanPolicy::ClassifyAmdArch(0x1002u, 0x1506u, "");
				TargetChecks m = t;
				m.hasRdna3 = (mendocinoArch == VulkanPolicy::AmdArch::Rdna3);
				m.hasRdna4 = (mendocinoArch == VulkanPolicy::AmdArch::Rdna4);
				CHECK(CheckTarget(m) == UnlockDecision::NotRdna3);
			}
			n = t; n.x64 = false; CHECK(CheckTarget(n) == UnlockDecision::BadTargetDll);
			n = t; n.amdSigned = false; CHECK(CheckTarget(n) == UnlockDecision::BadTargetDll);
		}
		CHECK(!ShouldOverrideLinAlgTierCap(1110, 4u, 0x10u));
		CHECK(!ShouldOverrideLinAlgTierCap(1110, 8u, 0u));
		CHECK(!ShouldOverrideLinAlgTierCap(1004, 4u, 0u));

		CHECK(ParseEnvControl(L"") == EnvControl::Auto);
		CHECK(ParseEnvControl(L"0") == EnvControl::Disabled);
		CHECK(ParseEnvControl(L"off") == EnvControl::Disabled);
		CHECK(ParseEnvControl(L"FALSE") == EnvControl::Disabled);
		CHECK(ParseEnvControl(L"force") == EnvControl::Force);
		CHECK(ParseEnvControl(L"2") == EnvControl::Force);

		const SessionLatchState rt = ParseSessionState(FormatSessionState({ 1u, true }));
		CHECK(rt.uncleanStreak == 1u && rt.armed);

		SessionLatchState next{};
		CHECK(EvaluateUnlockPolicy(false, true, EnvControl::Auto, { 0u, false }, false, next) == UnlockDecision::Proceed);
		CHECK(next.uncleanStreak == 0u && next.armed);

		// 1st unclean exit: still proceeds with streak=1
		CHECK(EvaluateUnlockPolicy(false, true, EnvControl::Auto, { 0u, true }, true, next) == UnlockDecision::Proceed);
		CHECK(next.uncleanStreak == 1u && next.armed);

		// Clean exit after 1st crash resets streak to 0
		CHECK(EvaluateUnlockPolicy(false, true, EnvControl::Auto, { 1u, true }, false, next) == UnlockDecision::Proceed);
		CHECK(next.uncleanStreak == 0u && next.armed);

		// 2nd consecutive unclean exit: latches off
		CHECK(EvaluateUnlockPolicy(false, true, EnvControl::Auto, { 1u, true }, true, next) == UnlockDecision::LatchedOff);
		CHECK(next.uncleanStreak == 2u && !next.armed);

		// Subsequent launch stays latched off even if previous session (without unlock) exited cleanly
		CHECK(EvaluateUnlockPolicy(false, true, EnvControl::Auto, { 2u, false }, false, next) == UnlockDecision::LatchedOff);
		CHECK(next.uncleanStreak == 2u && !next.armed);

		// Force override bypasses latch
		CHECK(EvaluateUnlockPolicy(false, true, EnvControl::Force, { 2u, false }, false, next) == UnlockDecision::ForceOverride);
		CHECK(next.uncleanStreak == 2u && next.armed);

		// Yield to standalone AmdLinAlgUnlock.asi
		CHECK(EvaluateUnlockPolicy(true, true, EnvControl::Auto, { 0u, false }, false, next) == UnlockDecision::YieldToStandaloneAsi);
		CHECK(!next.armed);

		// Missing target amdxc64.dll
		CHECK(EvaluateUnlockPolicy(false, false, EnvControl::Auto, { 0u, false }, false, next) == UnlockDecision::MissingTargetDll);

		// Disabled by env
		CHECK(EvaluateUnlockPolicy(false, true, EnvControl::Disabled, { 0u, false }, false, next) == UnlockDecision::DisabledByEnv);
	}


	// ---- v17r91: diagnostic completion stamp ring (WriteBufferImmediate only) ----
	{
		using namespace EvalDiag;
		using HR = CompletionStampRing::HarvestResult;
		{
			CompletionStampRing ring;
			uint32_t rb[CompletionStampRing::kRingSize]{};
			CHECK(ring.ConsumeSlot(0u, rb) == HR::None);
			uint32_t vals[CompletionStampRing::kRingSize]{};
			for (uint32_t i = 0u; i < CompletionStampRing::kRingSize; ++i)
			{
				const uint32_t slot = ring.NextSlot();
				CHECK(slot == i);
				CHECK(ring.ConsumeSlot(slot, rb) == HR::None);
				vals[i] = ring.PrepareStamp(slot, i != 5u);
				CHECK((i == 5u) == (vals[i] == 0u));
			}
			// GPU behind: nothing landed yet, slot 0 is late, not incomplete
			CHECK(ring.ConsumeSlot(0u, rb) == HR::Late);
			// slots 1..8 landed except 3: 3 was overtaken by later stamps -> incomplete
			for (uint32_t i = 1u; i <= 8u; ++i)
				if (i != 3u && i != 5u) rb[i] = vals[i];
			CHECK(ring.ConsumeSlot(1u, rb) == HR::Completed);
			CHECK(ring.ConsumeSlot(3u, rb) == HR::Incomplete);
			CHECK(ring.ConsumeSlot(5u, rb) == HR::Unknown);
			CHECK(ring.CompletedCount() == 1u && ring.IncompleteCount() == 1u && ring.UnknownCount() == 1u && ring.LateCount() == 1u);
			// Release: 2,4,6,7,8 landed; 9..15 in flight -> pending, never incomplete
			ring.FlushRemaining(rb);
			CHECK(ring.CompletedCount() == 6u);
			CHECK(ring.IncompleteCount() == 1u);
			CHECK(ring.PendingCount() == 7u);
			const std::string s = ring.FormatSummary("D3D12", "release");
			CHECK(s.find("completed=6 incomplete=1 late=1 pending=7 unknown=1") != std::string::npos);
			ring.Reset(true);
			CHECK(ring.TotalSampled() == 0u);
			CHECK(ring.NextSlot() == 0u);
		}
		{
			// Sequence wrap: later = 1 after 0xFFFFFFFF still counts as later
			CompletionStampRing ring;
			uint32_t rb[CompletionStampRing::kRingSize]{};
			const uint32_t a0 = ring.PrepareStamp(ring.NextSlot(), true);
			const uint32_t a1 = ring.PrepareStamp(ring.NextSlot(), true);
			rb[1] = a1;
			CHECK(a0 != 0u && a1 != 0u);
			CHECK(ring.ConsumeSlot(0u, rb) == HR::Incomplete);
		}
	}

	// --- v17r101: Model 18 NetworkPort backend & LinAlg shape selection policy (B5) ---
	{
		using namespace xefg_network_port;
		using xefg_dp4a_perf::DotSupportLevel;

		// 1) ParseNetworkPortBackendEnv
		{
			bool inv = false;
			CHECK(!ParseNetworkPortBackendEnv("", &inv).has_value() && !inv);
			CHECK(!ParseNetworkPortBackendEnv("  \t ", &inv).has_value() && !inv);
			CHECK(ParseNetworkPortBackendEnv("auto", &inv) == NetworkPortBackendPref::Auto && !inv);
			CHECK(ParseNetworkPortBackendEnv("0", &inv) == NetworkPortBackendPref::Auto && !inv);
			CHECK(ParseNetworkPortBackendEnv("DOT", &inv) == NetworkPortBackendPref::Dot && !inv);
			CHECK(ParseNetworkPortBackendEnv("dotproduct", &inv) == NetworkPortBackendPref::Dot && !inv);
			CHECK(ParseNetworkPortBackendEnv("1", &inv) == NetworkPortBackendPref::Dot && !inv);
			CHECK(ParseNetworkPortBackendEnv("LinAlg", &inv) == NetworkPortBackendPref::LinAlg && !inv);
			CHECK(ParseNetworkPortBackendEnv("2", &inv) == NetworkPortBackendPref::LinAlg && !inv);
			CHECK(ParseNetworkPortBackendEnv("off", &inv) == NetworkPortBackendPref::Off && !inv);
			CHECK(ParseNetworkPortBackendEnv("NONE", &inv) == NetworkPortBackendPref::Off && !inv);
			CHECK(ParseNetworkPortBackendEnv("3", &inv) == NetworkPortBackendPref::Off && !inv);
			CHECK(!ParseNetworkPortBackendEnv("ags", &inv).has_value() && inv);
			CHECK(!ParseNetworkPortBackendEnv("4", &inv).has_value() && inv);
			CHECK(ClampBackendPref(-1) == NetworkPortBackendPref::Auto);
			CHECK(ClampBackendPref(99) == NetworkPortBackendPref::Auto);
			CHECK(ClampBackendPref(2) == NetworkPortBackendPref::LinAlg);
		}

		// 2) ParseLinAlgShapeEnv & ResolveAliasedLinAlgShapeEnv
		{
			bool inv = false;
			CHECK(!ParseLinAlgShapeEnv("", &inv).has_value() && !inv);
			CHECK(ParseLinAlgShapeEnv("auto", &inv) == LinAlgShapePref::Auto && !inv);
			CHECK(ParseLinAlgShapeEnv("k16", &inv) == LinAlgShapePref::K16 && !inv);
			CHECK(ParseLinAlgShapeEnv("16x16x16", &inv) == LinAlgShapePref::K16 && !inv);
			CHECK(ParseLinAlgShapeEnv("k32", &inv) == LinAlgShapePref::K32 && !inv);
			CHECK(ParseLinAlgShapeEnv("16x32x8", &inv) == LinAlgShapePref::K32 && !inv);
			CHECK(ParseLinAlgShapeEnv("k32emu", &inv) == LinAlgShapePref::K32Emu && !inv);
			CHECK(ParseLinAlgShapeEnv("EMU", &inv) == LinAlgShapePref::K32Emu && !inv);
			CHECK(!ParseLinAlgShapeEnv("k64", &inv).has_value() && inv);

			// Precedence: primary > alias, empty primary falls through, invalid primary blocks alias
			auto ar = ResolveAliasedLinAlgShapeEnv("k16", "k32emu");
			CHECK(ar.value == LinAlgShapePref::K16 && !ar.usedAlias && !ar.invalid);
			ar = ResolveAliasedLinAlgShapeEnv("", "k32emu");
			CHECK(ar.value == LinAlgShapePref::K32Emu && ar.usedAlias && !ar.invalid);
			ar = ResolveAliasedLinAlgShapeEnv("bogus", "k32emu");
			CHECK(ar.value == LinAlgShapePref::Auto && !ar.usedAlias && ar.invalid);
			ar = ResolveAliasedLinAlgShapeEnv(std::nullopt, "   ");
			CHECK(ar.value == LinAlgShapePref::Auto && !ar.usedAlias && !ar.invalid);
		}

		// 3) ResolveLinAlgShape: K32Emu is NEVER auto-selected
		{
			auto sd = ResolveLinAlgShape({ false, true, true, LinAlgShapePref::K32Emu });
			CHECK(sd.shape == LinAlgShape::None && std::string_view(sd.reason) == "linalg_no_sm610");

			sd = ResolveLinAlgShape({ true, true, true, LinAlgShapePref::Auto });
			CHECK(sd.shape == LinAlgShape::K32 && std::string_view(sd.reason) == "linalg_k32_auto");

			sd = ResolveLinAlgShape({ true, true, false, LinAlgShapePref::Auto });
			CHECK(sd.shape == LinAlgShape::K16 && std::string_view(sd.reason) == "linalg_k16_auto");

			sd = ResolveLinAlgShape({ true, false, false, LinAlgShapePref::Auto });
			CHECK(sd.shape == LinAlgShape::None && std::string_view(sd.reason) == "linalg_selftest_failed");

			// Explicit K32Emu requires K16 self-test pass
			sd = ResolveLinAlgShape({ true, true, false, LinAlgShapePref::K32Emu });
			CHECK(sd.shape == LinAlgShape::K32Emu && std::string_view(sd.reason) == "linalg_k32emu_explicit");

			sd = ResolveLinAlgShape({ true, false, true, LinAlgShapePref::K32Emu });
			CHECK(sd.shape == LinAlgShape::None && std::string_view(sd.reason) == "linalg_selftest_failed");
		}

		// 4) ResolveNetworkPortBackend: Fallback / other paths ALWAYS None regardless of pref
		{
			NetworkPortInputs base{};
			base.runtimePath = xefg_dp4a_perf::kPathDp4aPerformance;
			base.model = xefg_dp4a_perf::kDp4aModel;
			base.isD3D12 = true;
			base.dotLevel = DotSupportLevel::Preferred;
			base.dotWaveSize = 64u;
			base.sm610 = true;
			base.selfTestK16Passed = true;
			base.selfTestK32Passed = true;

			// Fallback (path=2) is ALWAYS None, even when pref=Dot or pref=LinAlg
			auto fb = base;
			fb.runtimePath = xefg_dp4a_perf::kPathFallback;
			fb.pref = NetworkPortBackendPref::Dot;
			auto d = ResolveNetworkPortBackend(fb);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "other_path");
			fb.pref = NetworkPortBackendPref::LinAlg;
			d = ResolveNetworkPortBackend(fb);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "other_path");

			// XEFG_DP4A_PORT=0 always blocks, even when pref=Dot or pref=LinAlg
			auto portOff = base;
			portOff.portEnvDisabled = true;
			portOff.pref = NetworkPortBackendPref::Dot;
			d = ResolveNetworkPortBackend(portOff);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "port_env_disabled");

			// Degraded / wrong model / non-D3D12 -> None
			auto deg = base; deg.degradedToFallback = true;
			CHECK(ResolveNetworkPortBackend(deg).backend == NetworkPortBackend::None);
			auto m16 = base; m16.model = 16;
			CHECK(ResolveNetworkPortBackend(m16).backend == NetworkPortBackend::None);
			// Its U-Net, with the setting: on its own paths, too, but not beside the chain that RDNA 3 and 4 have
			for (const int32_t path : { 0, 4, 5 })
			{
				auto unet = m16;
				unet.runtimePath = path;
				unet.model16UNet = true;
				CHECK(ResolveNetworkPortBackend(unet).backend == ResolveNetworkPortBackend(base).backend && ResolveNetworkPortBackend(unet).backend != NetworkPortBackend::None);
				unet.amdMatrixCores = true;
				d = ResolveNetworkPortBackend(unet);
				CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "amd_unet_chain");
				unet.amdMatrixCores = false;
				unet.isD3D12 = false;
				CHECK(ResolveNetworkPortBackend(unet).backend == NetworkPortBackend::None);
				unet.isD3D12 = true;
				unet.portEnvDisabled = true;
				CHECK(ResolveNetworkPortBackend(unet).backend == NetworkPortBackend::None);
			}
			{
				auto other = base; // the setting says nothing about model 18
				other.model16UNet = other.amdMatrixCores = true;
				CHECK(ResolveNetworkPortBackend(other).backend == ResolveNetworkPortBackend(base).backend);
				other.runtimePath = 2;
				CHECK(ResolveNetworkPortBackend(other).backend == NetworkPortBackend::None);
			}
			auto vk = base; vk.isD3D12 = false;
			CHECK(ResolveNetworkPortBackend(vk).backend == NetworkPortBackend::None);

			// Off -> None ("backend_off")
			auto off = base; off.pref = NetworkPortBackendPref::Off;
			d = ResolveNetworkPortBackend(off);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "backend_off");

			// Auto: LinAlg (K32 > K16) > DotProduct (Preferred only) > None
			d = ResolveNetworkPortBackend(base);
			CHECK(d.backend == NetworkPortBackend::LinAlg && d.linAlgShape == LinAlgShape::K32);

			auto noSm610 = base; noSm610.sm610 = false;
			d = ResolveNetworkPortBackend(noSm610);
			CHECK(d.backend == NetworkPortBackend::DotProduct && d.dotWaveSize == 64u && std::string_view(d.reason) == "dot_preferred");

			// Auto on Pascal/RTX (Usable, not Preferred, no SM 6.10) -> None
			auto usableOnly = noSm610; usableOnly.dotLevel = DotSupportLevel::Usable; usableOnly.dotWaveSize = 32u;
			d = ResolveNetworkPortBackend(usableOnly);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "dot_usable_not_preferred");

			// Model 16 with its setting: there, too, as on RDNA 3's integrated graphics, whose matrix cores the networks don't run by. The game's clock decides then
			{
				auto usable16 = usableOnly;
				usable16.model = kPortedXmxModel;
				CHECK(ResolveNetworkPortBackend(usable16).backend == NetworkPortBackend::None);
				usable16.model16UNet = true;
				for (const int32_t path : { 0, 4, 5 })
				{
					usable16.runtimePath = path;
					d = ResolveNetworkPortBackend(usable16);
					CHECK(d.backend == NetworkPortBackend::DotProduct && d.dotWaveSize == 32u && std::string_view(d.reason) == "dot_usable_timed");
				}
				usable16.pref = NetworkPortBackendPref::Off;
				CHECK(ResolveNetworkPortBackend(usable16).backend == NetworkPortBackend::None);
				usable16.pref = NetworkPortBackendPref::Auto;
				usable16.dotLevel = DotSupportLevel::None;
				CHECK(ResolveNetworkPortBackend(usable16).backend == NetworkPortBackend::None);
			}

			// Explicit Dot on Usable (Pascal/RTX) -> DotProduct ("dot_forced")
			auto forceDot = usableOnly; forceDot.pref = NetworkPortBackendPref::Dot;
			d = ResolveNetworkPortBackend(forceDot);
			CHECK(d.backend == NetworkPortBackend::DotProduct && std::string_view(d.reason) == "dot_forced");

			// Explicit Dot when dotLevel == None -> None ("dot_unavailable")
			auto noDot = forceDot; noDot.dotLevel = DotSupportLevel::None;
			d = ResolveNetworkPortBackend(noDot);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "dot_unavailable");

			// Explicit LinAlg without SM 6.10 -> None ("linalg_no_sm610"), does NOT fall back to Dot
			auto forceLinAlgNoSm = noSm610; forceLinAlgNoSm.pref = NetworkPortBackendPref::LinAlg;
			d = ResolveNetworkPortBackend(forceLinAlgNoSm);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "linalg_no_sm610");

			// Explicit LinAlg with SM 6.10 + failed self-test -> None ("linalg_selftest_failed")
			auto forceLinAlgFail = base;
			forceLinAlgFail.pref = NetworkPortBackendPref::LinAlg;
			forceLinAlgFail.selfTestK16Passed = false;
			forceLinAlgFail.selfTestK32Passed = false;
			d = ResolveNetworkPortBackend(forceLinAlgFail);
			CHECK(d.backend == NetworkPortBackend::None && std::string_view(d.reason) == "linalg_selftest_failed");

			// Log formatting check
			const std::string logStr = FormatNetworkPortLog(d, NetworkPortBackendPref::LinAlg);
			CHECK(logStr.find("\"backend\":\"none\"") != std::string::npos);
			CHECK(logStr.find("\"linalg_shape\":\"none\"") != std::string::npos);
			CHECK(logStr.find("\"reason\":\"linalg_selftest_failed\"") != std::string::npos);

			// v17r102 (B6): LinAlg RTX50 tuning propagation & conv tile config table
			{
				auto rtx50K32 = base;
				rtx50K32.linAlgRtx50 = true;
				auto dec = ResolveNetworkPortBackend(rtx50K32);
				CHECK(dec.backend == NetworkPortBackend::LinAlg);
				CHECK(dec.linAlgShape == LinAlgShape::K32);
				CHECK(dec.linAlgRtx50);
				const std::string r50Log = FormatNetworkPortLog(dec, NetworkPortBackendPref::Auto);
				CHECK(r50Log.find("\"linalg_tuning\":\"rtx50\"") != std::string::npos);

				// K32 on RTX30/40 logs rtx30
				auto rtx30K32 = base;
				rtx30K32.linAlgRtx50 = false;
				dec = ResolveNetworkPortBackend(rtx30K32);
				CHECK(dec.backend == NetworkPortBackend::LinAlg && dec.linAlgShape == LinAlgShape::K32 && !dec.linAlgRtx50);
				const std::string r30Log = FormatNetworkPortLog(dec, NetworkPortBackendPref::Auto);
				CHECK(r30Log.find("\"linalg_tuning\":\"rtx30\"") != std::string::npos);

				// K16 never carries RTX50 tuning (no Rtx50 K16 kernel family)
				auto k16Only = rtx50K32;
				k16Only.selfTestK32Passed = false;
				dec = ResolveNetworkPortBackend(k16Only);
				CHECK(dec.backend == NetworkPortBackend::LinAlg && dec.linAlgShape == LinAlgShape::K16 && !dec.linAlgRtx50);
				const std::string k16Log = FormatNetworkPortLog(dec, NetworkPortBackendPref::Auto);
				CHECK(k16Log.find("linalg_tuning") == std::string::npos);

				// K32Emu explicit opt-in preserves RTX50 tuning
				auto k32EmuRtx50 = k16Only;
				k32EmuRtx50.shapePref = LinAlgShapePref::K32Emu;
				dec = ResolveNetworkPortBackend(k32EmuRtx50);
				CHECK(dec.backend == NetworkPortBackend::LinAlg && dec.linAlgShape == LinAlgShape::K32Emu && dec.linAlgRtx50);

				// The groups of the dot product kernels: enough for every pixel of any size, and no group without one
				{
					xefg_dp4a_fast::Kernels fast{};
					bool conv = true, unet = true;
					for (uint32_t w = 1u; w <= 70u; ++w)
						for (uint32_t h = 1u; h <= 40u; ++h)
						{
							for (const PortDotConv& c : { fast.coarseDown, fast.refineDown, fast.refineConv })
							{
								const auto g = ConvDotGroups(c, w, h, 224u);
								const uint32_t pixels = c.LANES * c.WAVES / c.KSPLIT * c.PX;
								conv = conv && g.x * pixels >= w * h && (g.x - 1u) * pixels < w * h && g.y * c.OC == 224u;
							}
							for (const PortUNetDotVariant& v : fast.unet)
							{
								if (!v.LANES)
									continue;
								const auto g = UNetDotGroups(v, w, h, 32u);
								const uint32_t threads = v.LANES * v.WAVES;
								const uint32_t tw = v.TW ? v.TW * v.PX : 0u, th = v.TW ? threads / v.TW : 0u;
								unet = unet && g.y * v.OC == 32u && (v.TW
									? g.x == ((w + tw - 1u) / tw) * ((h + th - 1u) / th)
									: g.x * threads >= w * h && (g.x - 1u) * threads < w * h); // PX is 1 there
							}
						}
					CHECK(conv);
					CHECK(unet);
					// The smaller U-Net's sizes: even, never larger than whole, and no more than one pixel away from the share that they are
					bool smaller = true;
					for (uint32_t n = 4u; n <= 2160u; ++n)
						for (const int32_t s : { 1, 2 })
						{
							const uint32_t is = ScaledUNetSize(n, s), four = n * (s == 1 ? 3u : 2u);
							smaller = smaller && is % 2u == 0u && is <= n && is * 4u + 4u >= four && is * 4u <= four + 4u;
						}
					CHECK(smaller);
					CHECK(ScaledUNetSize(960u, 1) == 720u && ScaledUNetSize(540u, 1) == 406u && ScaledUNetSize(960u, 2) == 480u && ScaledUNetSize(540u, 2) == 270u);
					{
						// The side frames of each multiplier, as bits: none at 2x, the second at 3x, then all but the middle one or two
						const uint32_t sides[] = { 0u, 0b10u, 0b101u, 0b1001u, 0b11011u, 0b110011u };
						for (uint32_t count = 1u; count <= 6u; ++count)
						{
							uint32_t is = 0u;
							for (uint32_t i = 0u; i <= count + 1u; ++i)
								if (IsSideFrame(i, count))
									is |= i >= 1u && i <= count ? 1u << (i - 1u) : 1u << 31u;
							CHECK(is == sides[count - 1u]);
						}
						CHECK(!IsSideFrame(1u, 0u) && !IsSideFrame(0u, 0u));
					}
					{
						// The U-Net's inner layers of an earlier frame. Nothing outside them reads what they make but the last one's output
						using namespace xefg_deep_reuse;
						bool alone = true;
						for (uint32_t i = 0u; i < xefg_unet_chain::kUNetSteps; ++i)
							if (const auto& d = xefg_unet_chain::kUNetDefs[i]; d.kind == xefg_unet_chain::UNetKind::Up && d.skip >= 0)
								alone = alone && (i > kLast ? static_cast<uint32_t>(d.skip) < kFirst : i < kFirst || static_cast<uint32_t>(d.skip) >= kFirst);
						CHECK(alone);
						// '1' for a frame that goes by the one before, a picture's frames in a row
						uint64_t picture = 0u;
						const auto run = [&](Places& places, int32_t every, uint32_t count, uint32_t pictures, auto&& change) {
							std::string said;
							for (uint32_t p = 0u; p < pictures; ++p)
							{
								++picture;
								for (uint32_t place = 1u; place <= count; ++place)
								{
									Frame f{ place, count, 7u, picture };
									uint64_t size = 960u;
									change(p, f, size);
									said += places.Take(every, f, size) ? '1' : '0';
								}
								said += ' ';
							}
							return said;
						};
						const auto none = [](uint32_t, Frame&, uint64_t&) {};
						{
							Places places;
							CHECK(run(places, 2, 1u, 6u, none) == "0 1 0 1 0 1 ");
						}
						{
							// Two of the three take turns with the third, so that no picture is much more work than the one before
							Places places;
							CHECK(run(places, 2, 3u, 6u, none) == "000 101 010 101 010 101 ");
						}
						{
							Places places;
							CHECK(run(places, 4, 3u, 10u, none) == "000 111 110 101 011 111 110 101 011 111 ");
						}
						{
							// Each place the same share in the long run, for every setting and multiplier
							bool share = true;
							for (int32_t every = 2; every <= kMostOf; ++every)
								for (uint32_t count = 1u; count <= kPlaces; ++count)
								{
									Places places;
									run(places, every, count, 8u, none);
									const std::string said = run(places, every, count, 12u, none);
									for (uint32_t place = 0u; place < count; ++place)
									{
										int32_t made = 0;
										for (uint32_t p = 0u; p < 12u; ++p)
											made += said[p * (count + 1u) + place] == '0';
										share = share && made == 12 / every;
									}
								}
							CHECK(share);
						}
						{
							// A cut that only the first frame of the picture tells of: all of them run, and the next picture's, which has nothing to go by
							Places places;
							run(places, 4, 2u, 8u, none);
							CHECK(run(places, 4, 2u, 5u, [](uint32_t p, Frame& f, uint64_t&) { f.cut = p == 1u && f.place == 1u; }).substr(3u, 9u) == "00 00 11 ");
						}
						{
							// The camera begins to turn, turns on, and stops
							Places places;
							run(places, 4, 1u, 8u, none);
							CHECK(run(places, 4, 1u, 9u, [](uint32_t p, Frame& f, uint64_t&) { f.turn = p >= 3u && p < 7u ? 0.05f : 0.002f * static_cast<float>(p % 2u); }).substr(6u) == "0 1 1 1 0 1 ");
						}
						{
							// Another size, another multiplier, another context, and a pause in which nobody asked
							Places places;
							bool anew = true;
							for (int turn = 0; turn < 2; ++turn)
							{
								run(places, 2, 1u, 1u, none);
								anew = anew && run(places, 2, 1u, 1u, [](uint32_t, Frame&, uint64_t& size) { size = 480u; }) == "0 ";
								anew = anew && run(places, 2, 1u, 1u, [](uint32_t, Frame& f, uint64_t&) { f.of = 8u; }) == "0 ";
								run(places, 2, 1u, 3u, none);
								++picture;
								anew = anew && run(places, 2, 1u, 1u, none) == "0 ";
							}
							anew = anew && run(places, 2, 2u, 1u, none) == "00 ";
							CHECK(anew);
						}
						{
							// Off, and a place that there is no tensor for
							Places places;
							CHECK(run(places, 1, 3u, 3u, none) == "000 000 000 ");
							Frame f{ kPlaces + 1u, kPlaces + 1u, 7u, 1u };
							CHECK(!places.Take(2, f, 1u) && !places.Take(2, (f.picture = 2u, f), 1u));
						}
					}
					CHECK(ScaledUNetSize(541u, 0) == 541u && ScaledUNetSize(541u, 3) == 541u && ScaledUNetSize(1u, 2) == 1u);
					// The picture in it, and that model 16's chains get sizes that fit: XeFG pads their input to 256 x 32
					CHECK(ScaledUNetPicture(320u, 512u, 256u) == 160u && ScaledUNetPicture(180u, 192u, 96u) == 90u && ScaledUNetPicture(181u, 192u, 144u) == 136u);
					bool fits = true;
					for (uint32_t pictureW = 1u; pictureW <= 2560u; pictureW += 37u)
						for (uint32_t pictureH = 1u; pictureH <= 1440u; pictureH += 41u)
							for (const int32_t s : { 0, 1, 2 })
							{
								const uint32_t w = (pictureW + 255u) / 256u * 256u, h = (pictureH + 31u) / 32u * 32u;
								const uint32_t partW = ScaledUNetSize(w, s), partH = ScaledUNetSize(h, s);
								uint32_t outW[xefg_unet_chain::kUNetSteps], outH[xefg_unet_chain::kUNetSteps];
								fits = fits && xefg_unet_chain::ComputeUNetDims(partW, partH, ScaledUNetPicture(pictureW, w, partW), ScaledUNetPicture(pictureH, h, partH), outW, outH);
							}
					CHECK(fits);
					const uint8_t blob[4]{};
					uint32_t filled = 0u;
					for (uint32_t i = 0u; i < xefg_dp4a_fast::kItemCount; ++i)
						xefg_dp4a_fast::SetBlob(fast, i, blob, i + 1u);
					xefg_dp4a_fast::SetBlob(fast, xefg_dp4a_fast::kItemCount, nullptr, 0u);
					for (const PortUNetDotVariant& v : fast.unet)
						filled += (v.blob != nullptr) == (v.LANES != 0u) ? 1u : 0u;
					CHECK(filled == 12u && fast.coarseDown.size == 1u && fast.refineDown.size == 2u && fast.refineConv.size == 3u &&
						fast.unet[0].size == 4u && fast.unet[7].size == 5u && fast.unet[9].size == 6u && fast.unet[11].size == 7u);
				}

				// ResolveLinAlgConvConfig spot checks against upstream NetworkPort.cpp:656-680
				CHECK(IsLinAlgK32Shape(LinAlgShape::K32));
				CHECK(IsLinAlgK32Shape(LinAlgShape::K32Emu));
				CHECK(!IsLinAlgK32Shape(LinAlgShape::K16));
				CHECK(!IsLinAlgK32Shape(LinAlgShape::None));

				// K16: In224 Small {2,2,6,3}, In224 Large {2,2,2,1}, In64 Medium {1,2,4,1}, Stride2In32 Medium {2,2,2,1}
				const auto cK16 = ResolveLinAlgConvConfig(LinAlgShape::K16, true, 0u, 0);
				CHECK(cK16.MT == 2u && cK16.NT == 2u && cK16.WAVES == 6u && cK16.KSPLIT == 3u);
				const auto cK16L = ResolveLinAlgConvConfig(LinAlgShape::K16, false, 0u, 2);
				CHECK(cK16L.MT == 2u && cK16L.NT == 2u && cK16L.WAVES == 2u && cK16L.KSPLIT == 1u);
				// K32 RTX30: In224 Small {2,2,6,3}, In64 Large {2,4,1,1}
				const auto cK32R30_00 = ResolveLinAlgConvConfig(LinAlgShape::K32, false, 0u, 0);
				CHECK(cK32R30_00.MT == 2u && cK32R30_00.NT == 2u && cK32R30_00.WAVES == 6u && cK32R30_00.KSPLIT == 3u);
				const auto cK32R30_22 = ResolveLinAlgConvConfig(LinAlgShape::K32, false, 2u, 2);
				CHECK(cK32R30_22.MT == 2u && cK32R30_22.NT == 4u && cK32R30_22.WAVES == 1u && cK32R30_22.KSPLIT == 1u);
				// K32 / K32Emu RTX50: In224 Small {2,2,3,3}, Stride2In112 Medium {1,2,6,3}
				const auto cK32R50_00 = ResolveLinAlgConvConfig(LinAlgShape::K32, true, 0u, 0);
				CHECK(cK32R50_00.MT == 2u && cK32R50_00.NT == 2u && cK32R50_00.WAVES == 3u && cK32R50_00.KSPLIT == 3u);
				const auto cK32R50_11 = ResolveLinAlgConvConfig(LinAlgShape::K32Emu, true, 1u, 1);
				CHECK(cK32R50_11.MT == 1u && cK32R50_11.NT == 2u && cK32R50_11.WAVES == 6u && cK32R50_11.KSPLIT == 3u);
			}
		}
	}

	// v17r103: Part A (EnableInterp=0 -> 1 resume reset) + Part B (HagsPolicy)
	{
		// Part A: kInterpResume formatting and enabled -> disabled -> enabled -> enabled simulation
		CHECK(FgResetPolicy::FormatReasons(FgResetPolicy::kInterpResume) == "interp_resume");
		CHECK(FgResetPolicy::FormatReasons(FgResetPolicy::kGameReset | FgResetPolicy::kInterpResume) == "game_reset,interp_resume");

		FgResetPolicy::InterpResumeSimulator sim{};
		// Warmup frame 0 -> establishes previous frame
		const auto s0 = sim.OnCapturedFrame(/*captured=*/true);
		CHECK(!s0.pairValid && !s0.resetHistory);
		// Frame 1 (enabled): pairValid=1
		const auto s1 = sim.OnCapturedFrame(/*captured=*/true);
		CHECK(s1.pairValid && !s1.resetHistory && s1.resetMask == 0u);
		const uint64_t genBeforeDisable = sim.shareFlowsGeneration;
		// Frame 2 (disabled): invalidates frames, arms resumeReset, bumps shareFlowsGeneration
		sim.OnInterpDisabled();
		CHECK(!sim.frameValid[0] && !sim.frameValid[1] && sim.resumeReset);
		CHECK(sim.shareFlowsGeneration == genBeforeDisable + 1u);
		// Frame 3 (enabled, resume): pairValid=0, resetHistory=1, kInterpResume set, resumeReset cleared
		const auto s3 = sim.OnCapturedFrame(/*captured=*/true);
		CHECK(!s3.pairValid && s3.resetHistory && (s3.resetMask == FgResetPolicy::kInterpResume) && !sim.resumeReset);
		// Frame 4 (enabled): pairs (Frame 3, Frame 4) with prev.resetHistory=1, pairValid=1
		const auto s4 = sim.OnCapturedFrame(/*captured=*/true);
		CHECK(s4.pairValid && !s4.resetHistory && s4.prevResetHistory && s4.resetMask == 0u);

		// Uncaptured resume frame keeps resumeReset armed until capture succeeds
		sim.OnInterpDisabled();
		const auto sFail = sim.OnCapturedFrame(/*captured=*/false);
		CHECK(!sFail.pairValid && sFail.resetHistory && sim.resumeReset);
		const auto sOk = sim.OnCapturedFrame(/*captured=*/true);
		CHECK(!sOk.pairValid && sOk.resetHistory && !sim.resumeReset);
		const auto sPair = sim.OnCapturedFrame(/*captured=*/true);
		CHECK(sPair.pairValid && !sPair.resetHistory && sPair.prevResetHistory);
	}
	{
		// Part B: HagsPolicy (ported from larp-more-better crates/larp-gpu/src/hags.rs + Unknown)
		using namespace HagsPolicy;
		constexpr uint32_t kWin10 = 19045u;
		constexpr uint32_t kWin11_24H2 = 26100u;

		// Adapter running state wins over registry mode and build
		const std::optional<uint32_t> modes[] = { std::nullopt, 0u, 1u, 2u };
		const uint32_t builds[] = { kWin10, kWin11_24H2 };
		for (const auto& m : modes)
		{
			for (uint32_t b : builds)
				CHECK(Resolve(true, m, b) == State::Running);
		}
		for (uint32_t b : builds)
		{
			CHECK(Resolve(false, std::nullopt, b) == State::Off);
			CHECK(Resolve(false, 0u, b) == State::Off);
			CHECK(Resolve(false, 1u, b) == State::Off);
			CHECK(Resolve(false, 2u, b) == State::AwaitingRestart);
		}

		// Missing HwSchMode falls back to Win11 default (>= 22000), Off (< 22000), or Unknown (build == 0)
		CHECK(Resolve(std::nullopt, std::nullopt, kWin11_24H2) == State::Win11Default);
		CHECK(Resolve(std::nullopt, std::nullopt, kFirstWin11Build) == State::Win11Default);
		CHECK(Resolve(std::nullopt, std::nullopt, kFirstWin11Build - 1u) == State::Off);
		CHECK(Resolve(std::nullopt, std::nullopt, kWin10) == State::Off);
		CHECK(Resolve(std::nullopt, std::nullopt, 0u) == State::Unknown);

		// Explicit HwSchMode decides when adapter query failed
		for (uint32_t b : builds)
		{
			CHECK(Resolve(std::nullopt, 2u, b) == State::SetOn);
			CHECK(Resolve(std::nullopt, 1u, b) == State::Off);
			CHECK(Resolve(std::nullopt, 0u, b) == State::Off);
		}
		CHECK(Resolve(std::nullopt, 7u, kWin11_24H2) == State::Win11Default);
		CHECK(Resolve(std::nullopt, 7u, kWin10) == State::Off);
		CHECK(Resolve(std::nullopt, 7u, 0u) == State::Unknown);

		// Caps bit helpers: bit 0 = supported, bit 1 = enabled/running
		CHECK(EnabledInCaps(0b0010u));
		CHECK(EnabledInCaps(0b0011u));
		CHECK(EnabledInCaps(0xFFFFFFFFu));
		CHECK(!EnabledInCaps(0u));
		CHECK(!EnabledInCaps(0b0001u));
		CHECK(!EnabledInCaps(0b0100u));
		CHECK(!EnabledInCaps(0b1101u));
		CHECK(SupportedInCaps(0b0001u));
		CHECK(SupportedInCaps(0b0011u));
		CHECK(!SupportedInCaps(0b0010u));

		// All 6 state names
		CHECK(std::string(StateName(State::Running)) == "running");
		CHECK(std::string(StateName(State::AwaitingRestart)) == "awaiting_restart");
		CHECK(std::string(StateName(State::Off)) == "off");
		CHECK(std::string(StateName(State::SetOn)) == "set_on");
		CHECK(std::string(StateName(State::Win11Default)) == "win11_default");
		CHECK(std::string(StateName(State::Unknown)) == "unknown");
	}


	// v17r104: Frame Warp D0 (WarpProbePolicy.h) — AxisCalibrator, view-matrix delta, lag estimator, session
	{
		using namespace warp_probe;

		// Env parsing
		CHECK(ParseBoolEnv("1"));
		CHECK(ParseBoolEnv(" 1 "));
		CHECK(ParseBoolEnv("true"));
		CHECK(ParseBoolEnv("TRUE"));
		CHECK(ParseBoolEnv("yes"));
		CHECK(ParseBoolEnv("On"));
		CHECK(!ParseBoolEnv(""));
		CHECK(!ParseBoolEnv("0"));
		CHECK(!ParseBoolEnv("false"));
		CHECK(!ParseBoolEnv("off"));
		CHECK(!ParseBoolEnv("2"));

		// A stale initial scale must not permanently exclude the gameplay scale.
		{
			auto feed = [](AxisCalibrator& cal, uint64_t& tick, double scale, int n) {
				for (int i = 0; i < n; ++i)
					cal.Measure(20.0, 20.0 * scale, false, tick += 40);
			};
			for (double initial : { 0.000498, -0.0002385, 0.0041 })
			{
				const double target = initial < 0 ? -0.00243 : (initial > 0.003 ? 0.000498 : 0.0041);
				AxisCalibrator cal;
				uint64_t tick = 100;
				feed(cal, tick, initial, 40);
				feed(cal, tick, target, 70);
				CHECK(cal.Trust() == 0 && cal.Reacquires() == 0);
				for (int i = 0; i < 30 && cal.Reacquires() == 0; ++i)
					feed(cal, tick, target, 1);
				CHECK(cal.Reacquires() == 1 && cal.Trust() == 0 && !cal.IsTrusted());
				CHECK(cal.PerUnitFreezeMs(tick) == 0 && cal.PerUnit() == 0.0);
				CHECK(std::abs(cal.RawPerUnit() - target) < 1e-9);
				feed(cal, tick, target, kTrustOn);
				CHECK(cal.IsTrusted() && !cal.ModeJustSwitched());
				feed(cal, tick, target, 300);
				CHECK(cal.Reacquires() == 1);
			}
			AxisCalibrator cal;
			uint64_t tick = 100;
			feed(cal, tick, 0.001, 40);
			feed(cal, tick, 0.0005, 40);
			CHECK(cal.IsScaleKnown(AxisMode::Aim));
			feed(cal, tick, -0.008, 100);
			CHECK(cal.Reacquires() == 0);
			for (int i = 0; i < 100; ++i)
				feed(cal, tick, (i % 2) ? 0.008 : 0.004, 1);
			CHECK(cal.Reacquires() == 0);
			cal.SoftReset();
			feed(cal, tick, 0.008, 14);
			CHECK(cal.Reacquires() == 0);
			cal.NoteGap();
			feed(cal, tick, 0.008, 14);
			CHECK(cal.Reacquires() == 0);
			feed(cal, tick, 0.008, 1);
			CHECK(cal.Reacquires() == 1 && !cal.IsScaleKnown(AxisMode::Aim));
			CHECK(cal.Mode() == AxisMode::Normal && cal.TotalSamples() == 309);
			cal.Reset();
			CHECK(cal.Reacquires() == 0);
		}

		// 1. Vodka port: axis_calibrator_learns_scale_and_gates_trust
		{
			AxisCalibrator cal(6.0, 4000.0, 2e-5);
			CHECK(!cal.IsTrusted());
			const double trueScale = 0.0018;
			for (int i = 0; i < 20; ++i)
				cal.Measure(20.0, 20.0 * trueScale);
			CHECK(cal.IsTrusted());
			CHECK(std::abs(cal.PerUnit() - trueScale) < 1e-6);

			// Sudden unpredicted camera jump cuts trust.
			for (int i = 0; i < 5; ++i)
				cal.Measure(20.0, 20.0 * trueScale * 2.5);
			CHECK(!cal.IsTrusted());
		}

		// 2. Vodka port: calibrator_weight_eases_up_and_down_without_jumps
		{
			AxisCalibrator cal(6.0, 4000.0, 2e-5);
			const double scale = 0.001;
			double last = 0.0;
			int steps = 0;
			for (int i = 0; i < 40; ++i)
			{
				cal.Measure(20.0, 20.0 * scale);
				const double w = cal.WeightedScale() / scale;
				CHECK(w >= last - 1e-12 && w - last <= 0.35 + 1e-9);
				if (w > 0.0 && w < 0.95)
					++steps;
				last = w;
			}
			CHECK(cal.IsTrusted() && last > 0.99 && steps >= 4);

			bool fell = false;
			for (int i = 0; i < 24; ++i)
			{
				cal.Measure(20.0, -20.0 * scale);
				const double w = cal.WeightedScale() / scale;
				CHECK(w >= 0.5 * last - 1e-12);
				fell = fell || (w < last);
				last = w;
			}
			CHECK(fell && last < 0.01);
			cal.Reset();
			CHECK(cal.Eased() == 0.0);
			CHECK(!cal.IsKnown());
			CHECK(cal.Trust() == 0);
		}

		// 4. Negative sign (Y-invert), auto-turn penalty, out-of-range & non-finite guards
		{
			AxisCalibrator cal(6.0, 4000.0, 2e-5);
			const double negScale = -0.0015;
			for (int i = 0; i < 20; ++i)
				cal.Measure(25.0, 25.0 * negScale);
			CHECK(cal.IsTrusted());
			CHECK(std::abs(cal.PerUnit() - negScale) < 1e-6);

			const int trustBefore = cal.Trust();
			// Tiny camera jitter with zero mouse does not trigger auto-turn penalty
			cal.Measure(0.0, 0.005);
			CHECK(cal.Trust() == trustBefore);
			CHECK(cal.AutoTurns() == 0u);

			// Real auto-turn (cutscene/vehicle) cuts trust by 3 and increments AutoTurns
			cal.Measure(0.0, 0.05);
			CHECK(cal.Trust() == std::max(0, trustBefore - kTrustCut));
			CHECK(cal.AutoTurns() == 1u);

			// Non-finite input does not corrupt state
			const double nanVal = std::numeric_limits<double>::quiet_NaN();
			cal.Measure(nanVal, 0.01);
			cal.Measure(20.0, nanVal);
			CHECK(std::isfinite(cal.RawPerUnit()));
			CHECK(std::isfinite(cal.Eased()));

			// Delta below min_delta or above max_delta is not pushed into calibration window
			AxisCalibrator smallCal(6.0, 4000.0, 2e-5);
			for (int i = 0; i < 15; ++i)
			{
				smallCal.Measure(2.0, 0.004);
				smallCal.Measure(5000.0, 10.0);
			}
			CHECK(smallCal.TotalSamples() == 0u);
			CHECK(!smallCal.IsKnown());
		}

		// 5. Pure view-matrix angle extraction (row-major AND column-major, Y-up AND Z-up)
		auto buildRowMajorViewYUp = [](double yaw, double pitch, double tx, double ty, double tz) {
			const double cy = std::cos(yaw), sy = std::sin(yaw);
			const double cp = std::cos(pitch), sp = std::sin(pitch);
			const double rx = cy, ry = 0.0, rz = -sy;
			const double fx = sy * cp, fy = sp, fz = cy * cp;
			const double ux = -sy * sp, uy = cp, uz = -cy * sp;
			std::array<float, 16> m{};
			m[0] = static_cast<float>(rx);  m[1] = static_cast<float>(ux);  m[2] = static_cast<float>(fx);  m[3] = 0.0f;
			m[4] = static_cast<float>(ry);  m[5] = static_cast<float>(uy);  m[6] = static_cast<float>(fy);  m[7] = 0.0f;
			m[8] = static_cast<float>(rz);  m[9] = static_cast<float>(uz);  m[10] = static_cast<float>(fz); m[11] = 0.0f;
			m[12] = static_cast<float>(tx); m[13] = static_cast<float>(ty); m[14] = static_cast<float>(tz); m[15] = 1.0f;
			return m;
		};

		auto transpose4x4 = [](const std::array<float, 16>& in) {
			std::array<float, 16> out{};
			for (int r = 0; r < 4; ++r)
				for (int c = 0; c < 4; ++c)
					out[r * 4 + c] = in[c * 4 + r];
			return out;
		};

		{
			// Row-major pure yaw
			const auto v0 = buildRowMajorViewYUp(0.2, 0.0, -5.0, -2.0, -10.0);
			const auto v1 = buildRowMajorViewYUp(0.2 + 0.05, 0.0, -5.0, -2.0, -10.0);
			const auto dYaw = ExtractCameraDeltaFromViewMatrix(v0.data(), v1.data(), MatrixLayout::Auto);
			CHECK(dYaw.valid && !dYaw.isJump);
			CHECK(dYaw.detectedLayout == MatrixLayout::RowMajor);
			CHECK(std::abs(dYaw.dyaw - 0.05) < 1e-5);
			CHECK(std::abs(dYaw.dpitch) < 1e-5);

			// Row-major pure pitch
			const auto v2 = buildRowMajorViewYUp(0.2, 0.03, -5.0, -2.0, -10.0);
			const auto dPitch = ExtractCameraDeltaFromViewMatrix(v0.data(), v2.data(), MatrixLayout::Auto);
			CHECK(dPitch.valid && !dPitch.isJump);
			CHECK(std::abs(dPitch.dyaw) < 1e-5);
			CHECK(std::abs(dPitch.dpitch - 0.03) < 1e-5);

			// Column-major (transposed with non-zero translation -> Auto detects ColumnMajor)
			const auto c0 = transpose4x4(v0);
			const auto c1 = transpose4x4(v1);
			const auto c2 = transpose4x4(v2);
			const auto dcYaw = ExtractCameraDeltaFromViewMatrix(c0.data(), c1.data(), MatrixLayout::Auto);
			CHECK(dcYaw.valid && !dcYaw.isJump);
			CHECK(dcYaw.detectedLayout == MatrixLayout::ColumnMajor);
			CHECK(std::abs(dcYaw.dyaw - 0.05) < 1e-5);
			CHECK(std::abs(dcYaw.dpitch) < 1e-5);

			const auto dcPitch = ExtractCameraDeltaFromViewMatrix(c0.data(), c2.data(), MatrixLayout::Auto);
			CHECK(dcPitch.valid && !dcPitch.isJump);
			CHECK(dcPitch.detectedLayout == MatrixLayout::ColumnMajor);
			CHECK(std::abs(dcPitch.dyaw) < 1e-5);
			CHECK(std::abs(dcPitch.dpitch - 0.03) < 1e-5);

			// Column-major at origin (zero translation) with explicit ColumnMajor layout
			const auto cOrig0 = transpose4x4(buildRowMajorViewYUp(0.0, 0.0, 0.0, 0.0, 0.0));
			const auto cOrig1 = transpose4x4(buildRowMajorViewYUp(-0.04, 0.02, 0.0, 0.0, 0.0));
			const auto dcOrig = ExtractCameraDeltaFromViewMatrix(cOrig0.data(), cOrig1.data(), MatrixLayout::ColumnMajor);
			CHECK(dcOrig.valid && !dcOrig.isJump);
			CHECK(std::abs(dcOrig.dyaw - (-0.04)) < 1e-4);
			CHECK(std::abs(dcOrig.dpitch - 0.02) < 1e-4);

			// World Z-up (Unreal convention) row-major: forward +X, right +Y, up +Z
			auto buildRowMajorViewZUp = [](double yaw, double pitch) {
				const double cy = std::cos(yaw), sy = std::sin(yaw);
				const double cp = std::cos(pitch), sp = std::sin(pitch);
				const double fx = cy * cp, fy = sy * cp, fz = sp;
				const double rx = -sy, ry = cy, rz = 0.0;
				const double ux = -cy * sp, uy = -sy * sp, uz = cp;
				std::array<float, 16> m{};
				m[0] = static_cast<float>(rx); m[1] = static_cast<float>(ux); m[2] = static_cast<float>(fx); m[3] = 0.0f;
				m[4] = static_cast<float>(ry); m[5] = static_cast<float>(uy); m[6] = static_cast<float>(fy); m[7] = 0.0f;
				m[8] = static_cast<float>(rz); m[9] = static_cast<float>(uz); m[10] = static_cast<float>(fz); m[11] = 0.0f;
				m[12] = 1.0f; m[13] = 2.0f; m[14] = 3.0f; m[15] = 1.0f;
				return m;
			};
			const auto z0 = buildRowMajorViewZUp(0.1, 0.0);
			const auto z1 = buildRowMajorViewZUp(0.1 + 0.06, 0.025);
			const auto dz = ExtractCameraDeltaFromViewMatrix(z0.data(), z1.data(), MatrixLayout::RowMajor);
			CHECK(dz.valid && !dz.isJump);
			CHECK(std::abs(dz.dyaw - 0.06) < 1e-4);
			CHECK(std::abs(dz.dpitch - 0.025) < 1e-4);

			// Camera cut jump (> 0.61 rad)
			const auto vJump = buildRowMajorViewYUp(0.2 + 1.0, 0.0, -5.0, -2.0, -10.0);
			const auto dJump = ExtractCameraDeltaFromViewMatrix(v0.data(), vJump.data());
			CHECK(dJump.valid && dJump.isJump);

			// Invalid matrices (all zero & NaN)
			std::array<float, 16> zeros{};
			CHECK(!IsValidViewMatrix(zeros.data()));
			CHECK(!ExtractCameraDeltaFromViewMatrix(zeros.data(), v0.data()).valid);
			auto nanMat = v0;
			nanMat[5] = std::numeric_limits<float>::quiet_NaN();
			CHECK(!IsValidViewMatrix(nanMat.data()));
			CHECK(!ExtractCameraDeltaFromViewMatrix(nanMat.data(), v0.data()).valid);
		}

		// 6. LagEstimator tests (lags 0, 1, 2, 3, 6 + negative sensitivity + idle)
		{
			const int testLags[] = { 0, 1, 2, 3, 6 };
			for (int trueLag : testLags)
			{
				LagEstimator est;
				std::array<double, 32> dxSeq{};
				for (int t = 0; t < 32; ++t)
				{
					static constexpr double kPattern[11] = { 20.0, -15.0, 35.0, 0.0, -30.0, 10.0, 40.0, -25.0, 5.0, -40.0, 18.0 };
					dxSeq[t] = kPattern[t % 11];
					const double scale = (trueLag % 2 == 0) ? 0.0015 : -0.0015;
					const double yaw = (t >= trueLag) ? (dxSeq[t - trueLag] * scale) : 0.0;
					est.Push(dxSeq[t], yaw);
				}
				CHECK(est.EstimateLagFrames() == trueLag);
			}

			LagEstimator idleEst;
			for (int t = 0; t < 20; ++t)
				idleEst.Push(0.0, 0.0);
			CHECK(idleEst.EstimateLagFrames() == -1);
		}

		// 7. WarpProbeSession end-to-end: calibration -> trusted, 5s throttle, reset on fg_reset
		{
			WarpProbeSession sess;
			double yaw = 0.0;
			double pitch = 0.0;
			uint64_t tick = 1000;
			const auto vInit = buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0);
			sess.ObserveFrame(vInit.data(), 0, 0, false, tick);
			CHECK(!sess.ShouldEmitLog(tick, 5000));

			for (int i = 0; i < 25; ++i)
			{
				tick += 16;
				const int64_t dx = (i % 3 == 0) ? 25 : ((i % 3 == 1) ? -20 : 30);
				yaw += static_cast<double>(dx) * 0.0012;
				const auto v = buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0);
				sess.ObserveFrame(v.data(), dx, 0, false, tick);
			}
			CHECK(sess.YawCal().IsTrusted());
			CHECK(!sess.PitchCal().IsTrusted());

			for (int i = 0; i < 25; ++i)
			{
				tick += 16;
				const int64_t dy = (i % 2 == 0) ? 20 : -18;
				pitch += static_cast<double>(dy) * (-0.0010);
				const auto v = buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0);
				sess.ObserveFrame(v.data(), 0, dy, false, tick);
			}
			CHECK(sess.YawCal().IsTrusted());
			CHECK(sess.PitchCal().IsTrusted());
			CHECK(std::abs(sess.YawCal().PerUnit() - 0.0012) < 1e-4);
			CHECK(std::abs(sess.PitchCal().PerUnit() - (-0.0010)) < 1e-4);

			CHECK(!sess.ShouldEmitLog(1000 + 4999, 5000));
			CHECK(sess.ShouldEmitLog(1000 + 5000, 5000));
			CHECK(!sess.ShouldEmitLog(1000 + 9999, 5000));
			CHECK(sess.ShouldEmitLog(1000 + 10000, 5000));

			const std::string json = sess.FormatJson();
			CHECK(json.find("\"yaw_per_unit\":") != std::string::npos);
			CHECK(json.find("\"pitch_per_unit\":") != std::string::npos);
			CHECK(json.find("\"trust_yaw\":") != std::string::npos);
			CHECK(json.find("\"trust_pitch\":") != std::string::npos);
			CHECK(json.find("\"trusted\":true") != std::string::npos);
			CHECK(json.find("\"lag_frames\":0") != std::string::npos);
			CHECK(json.find("\"lag_raw\":") != std::string::npos);
			CHECK(json.find("\"samples\":") != std::string::npos);
			CHECK(json.find("\"auto_turn\":0") != std::string::npos);

			// v17r118 (D0b): fg_reset performs SoftReset (caps trust <= 5, preserves per_unit & smoothed lag)
			sess.ObserveFrame(vInit.data(), 20, 20, true, tick + 16);
			CHECK(!sess.YawCal().IsTrusted());
			CHECK(!sess.PitchCal().IsTrusted());
			CHECK(sess.YawCal().Trust() <= kSoftResetTrustCap);
			CHECK(sess.PitchCal().Trust() <= kSoftResetTrustCap);
			CHECK(std::abs(sess.YawCal().RawPerUnit() - 0.0012) < 1e-4);
			CHECK(std::abs(sess.PitchCal().RawPerUnit() - (-0.0010)) < 1e-4);
			CHECK(sess.Lag().EstimateLagFrames() == 0);
			CHECK(sess.Lag().EstimateRawLagFrames() == -1);
			CHECK(sess.SoftResets() >= 1u);
			CHECK(sess.FormatJson().find("\"trusted\":false") != std::string::npos);

			// HardReset clears sensitivity and smoothed lag (game/device teardown)
			sess.HardReset();
			CHECK(sess.YawCal().RawPerUnit() == 0.0);
			CHECK(sess.PitchCal().RawPerUnit() == 0.0);
			CHECK(sess.YawCal().Trust() == 0);
			CHECK(sess.Lag().EstimateLagFrames() == -1);
			CHECK(sess.HardResets() == 1u);
		}

		// 8. v17r118 (D0b): synthetic lag=3 + 2-frame smoothing sequence with pauses -> trust >= 10 held, auto_turn == 0
		{
			WarpProbeSession sess;
			double yaw = 0.0;
			double pitch = 0.0;
			uint64_t tick = 2000;
			const auto v0 = buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0);
			sess.ObserveFrame(v0.data(), 0, 0, false, tick);

			constexpr int kTrueLag = 3;
			constexpr double kYawSens = 0.00065;
			constexpr double kPitchSens = -0.00055;
			// Alternating pan bursts with pauses so smoothing tails occur after mouse stops
			std::vector<int64_t> dxHist;
			std::vector<int64_t> dyHist;
			auto genDx = [](int t) -> int64_t {
				if (t < 24) return (t % 4 == 0) ? 35 : ((t % 4 == 1) ? -25 : ((t % 4 == 2) ? 30 : -20)); // rich excitation for lag lock
				if (t < 56) return 28;   // steady right pan
				if (t < 64) return 0;    // pause (triggers 2-frame smoothing tail!)
				if (t < 96) return -26;  // steady left pan
				if (t < 104) return 0;   // pause (triggers 2-frame smoothing tail!)
				return 24;               // steady right pan
			};
			auto genDy = [](int t) -> int64_t {
				if (t < 24) return 0;
				if (t < 56) return 22;
				if (t < 64) return 0;
				if (t < 96) return -20;
				if (t < 104) return 0;
				return 20;
			};

			int trustAfterFirstPause = 0;
			int trustAfterSecondPause = 0;
			for (int t = 0; t < 130; ++t)
			{
				tick += 16;
				const int64_t dx = genDx(t);
				const int64_t dy = genDy(t);
				dxHist.push_back(dx);
				dyHist.push_back(dy);

				// 3-frame pipeline lag + 2-frame smoothing (0.65 * input[t-3] + 0.35 * input[t-4])
				const double effDx =
					((t >= kTrueLag) ? 0.65 * static_cast<double>(dxHist[t - kTrueLag]) : 0.0) +
					((t >= kTrueLag + 1) ? 0.35 * static_cast<double>(dxHist[t - kTrueLag - 1]) : 0.0);
				const double effDy =
					((t >= kTrueLag) ? 0.65 * static_cast<double>(dyHist[t - kTrueLag]) : 0.0) +
					((t >= kTrueLag + 1) ? 0.35 * static_cast<double>(dyHist[t - kTrueLag - 1]) : 0.0);

				yaw += effDx * kYawSens;
				pitch += effDy * kPitchSens;
				const auto v = buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0);
				sess.ObserveFrame(v.data(), dx, dy, false, tick);

				if (t == 63)
					trustAfterFirstPause = sess.YawCal().Trust();
				if (t == 103)
					trustAfterSecondPause = sess.YawCal().Trust();
			}

			CHECK(sess.Lag().EstimateLagFrames() == kTrueLag);
			CHECK(sess.YawCal().IsTrusted());
			CHECK(sess.PitchCal().IsTrusted());
			CHECK(sess.YawCal().Trust() >= kTrustOn);
			CHECK(sess.PitchCal().Trust() >= kTrustOn);
			CHECK(trustAfterFirstPause >= kTrustOn);
			CHECK(trustAfterSecondPause >= kTrustOn);
			CHECK(sess.YawCal().AutoTurns() == 0u);
			CHECK(sess.PitchCal().AutoTurns() == 0u);
			CHECK(std::abs(sess.YawCal().PerUnit() - kYawSens) < 1e-4);
			CHECK(std::abs(sess.PitchCal().PerUnit() - kPitchSens) < 1e-4);

			// Camera jump triggers SoftReset: preserves sensitivity, caps trust <= 5
			yaw += 1.0;
			const auto vJump = buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0);
			sess.ObserveFrame(vJump.data(), 0, 0, false, tick + 16);
			CHECK(sess.YawCal().Trust() <= kSoftResetTrustCap);
			CHECK(std::abs(sess.YawCal().RawPerUnit() - kYawSens) < 1e-4);

			// True auto_turn after > lag + 2 quiet frames increments auto_turn
			for (int q = 0; q < kTrueLag + 4; ++q)
			{
				tick += 16;
				const double autoYaw = (q >= kTrueLag + 2) ? 0.03 : 0.0;
				yaw += autoYaw;
				const auto v = buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0);
				sess.ObserveFrame(v.data(), 0, 0, false, tick);
			}
			CHECK(sess.YawCal().AutoTurns() >= 1u);
		}

		// 9. v17r118 (D0b): LagEstimator 5-window mode + 2-consecutive-window hysteresis
		{
			LagEstimator est;
			std::vector<double> dxHist;
			// First lock firmly to lag=2
			static constexpr double kPat[11] = { 24.0, -18.0, 32.0, -12.0, 28.0, -35.0, 15.0, 40.0, -22.0, 10.0, -30.0 };
			for (int t = 0; t < 30; ++t)
			{
				const double dx = kPat[t % 11];
				dxHist.push_back(dx);
				const double y = (t >= 2) ? dxHist[t - 2] * 0.001 : 0.0;
				est.Push(dx, y);
			}
			CHECK(est.EstimateLagFrames() == 2);
			CHECK(est.EstimateRawLagFrames() == 2);

			// Single noisy frame cannot flip smoothed lag
			dxHist.push_back(25.0);
			est.Push(25.0, -0.04);
			CHECK(est.EstimateLagFrames() == 2);

			// Sustained shift to lag=4 eventually wins mode for 2 consecutive windows and switches
			for (int t = 0; t < 35; ++t)
			{
				const double dx = kPat[t % 11];
				dxHist.push_back(dx);
				const double y = dxHist[dxHist.size() - 1u - 4u] * 0.001;
				est.Push(dx, y);
			}
			CHECK(est.EstimateLagFrames() == 4);
			CHECK(est.EstimateRawLagFrames() == 4);
		}

		// 10. v17r127 (warp probe B2): 2-slot Normal/Aim per axis, EvaluateAxisLatch, SoftReset/Reset, gap & JSON counters
		{
			// 10a. Normal (0.00106) -> Aim (0.00060) -> fast switch back to Normal in <= 4 frames
			{
				AxisCalibrator cal;
				uint64_t tick = 1000;
				for (int i = 0; i < 20; ++i)
				{
					tick += 16;
					cal.Measure(25.0, 25.0 * 0.00106, false, tick);
				}
				CHECK(cal.IsTrusted());
				CHECK(cal.Mode() == AxisMode::Normal);
				CHECK(std::abs(cal.Scale(AxisMode::Normal) - 0.00106) < 1e-6);
				CHECK(!cal.IsScaleKnown(AxisMode::Aim));
				CHECK(cal.ModeSwitches() == 0u);

				// Enter Aim (0.00060, ~0.57x Normal -> >25% gap): learns Aim via median consensus and switches
				for (int i = 0; i < 16; ++i)
				{
					tick += 16;
					cal.Measure(25.0, 25.0 * 0.00060, false, tick);
				}
				CHECK(cal.Mode() == AxisMode::Aim);
				CHECK(cal.IsScaleKnown(AxisMode::Normal));
				CHECK(cal.IsScaleKnown(AxisMode::Aim));
				CHECK(std::abs(cal.Scale(AxisMode::Normal) - 0.00106) < 1e-6);
				CHECK(std::abs(cal.Scale(AxisMode::Aim) - 0.00060) < 1e-6);
				CHECK(std::abs(cal.RawPerUnit() - 0.00060) < 1e-6);
				CHECK(cal.ModeSwitches() == 1u);

				// Rebuild trust in Aim so ModeJustSwitched clears
				for (int i = 0; i < 12; ++i)
				{
					tick += 16;
					cal.Measure(25.0, 25.0 * 0.00060, false, tick);
				}
				CHECK(cal.IsTrusted());
				CHECK(!cal.ModeJustSwitched());

				// Return to Normal: fast switch must trigger within <= 4 frames
				int framesToReturn = 0;
				for (int i = 1; i <= 4; ++i)
				{
					tick += 16;
					cal.Measure(25.0, 25.0 * 0.00106, false, tick);
					if (cal.Mode() == AxisMode::Normal)
					{
						framesToReturn = i;
						break;
					}
				}
				CHECK(framesToReturn >= 3 && framesToReturn <= 4);
				CHECK(cal.Mode() == AxisMode::Normal);
				CHECK(cal.ModeSwitches() == 2u);
				CHECK(cal.ModeJustSwitched());
				CHECK(cal.Trust() <= kModeSwitchTrust);
				CHECK(std::abs(cal.RawPerUnit() - 0.00106) < 1e-6);
			}

			// 10b. Independent negative pitch (-0.00061 -> -0.000415 = 0.68x): std::abs slot assignment works
			{
				AxisCalibrator pitchCal;
				uint64_t tick = 2000;
				constexpr double kPitchNormal = -0.00061;
				constexpr double kPitchAim = -0.00061 * 0.68; // ~ -0.0004148
				for (int i = 0; i < 20; ++i)
				{
					tick += 16;
					pitchCal.Measure(20.0, 20.0 * kPitchNormal, false, tick);
				}
				CHECK(pitchCal.Mode() == AxisMode::Normal);
				CHECK(std::abs(pitchCal.Scale(AxisMode::Normal) - kPitchNormal) < 1e-6);

				for (int i = 0; i < 16; ++i)
				{
					tick += 16;
					pitchCal.Measure(20.0, 20.0 * kPitchAim, false, tick);
				}
				CHECK(pitchCal.Mode() == AxisMode::Aim);
				CHECK(std::abs(pitchCal.Scale(AxisMode::Normal) - kPitchNormal) < 1e-6);
				CHECK(std::abs(pitchCal.Scale(AxisMode::Aim) - kPitchAim) < 1e-6);
				CHECK(pitchCal.ModeSwitches() == 1u);
			}

			// 10c. +-12% noise over 200 frames -> mode_switches == 0
			{
				AxisCalibrator cal;
				uint64_t tick = 3000;
				static constexpr double kNoise[8] = { 0.88, 1.12, 0.94, 1.07, 0.90, 1.10, 0.96, 1.04 };
				for (int i = 0; i < 200; ++i)
				{
					tick += 16;
					cal.Measure(24.0, 24.0 * 0.0010 * kNoise[i % 8], false, tick);
				}
				CHECK(cal.IsTrusted());
				CHECK(cal.Mode() == AxisMode::Normal);
				CHECK(!cal.IsScaleKnown(AxisMode::Aim));
				CHECK(cal.ModeSwitches() == 0u);
			}

			// 10d. Full 5-row EvaluateAxisLatch truth table + +-0.1 -> +-0.035 clamp
			{
				const auto rUntrusted = EvaluateAxisLatch(AxisLatchInputs{ false, 0, false, 0.001, 0.01 });
				CHECK(!rUntrusted.allowed && rUntrusted.warpRad == 0.0 && std::strcmp(rUntrusted.reason, "untrusted") == 0);

				const auto rFrozen = EvaluateAxisLatch(AxisLatchInputs{ true, kLatchMaxFreezeMs + 1, false, 0.001, 0.01 });
				CHECK(!rFrozen.allowed && rFrozen.warpRad == 0.0 && std::strcmp(rFrozen.reason, "frozen") == 0);

				const auto rMode = EvaluateAxisLatch(AxisLatchInputs{ true, kLatchMaxFreezeMs, true, 0.001, 0.01 });
				CHECK(!rMode.allowed && rMode.warpRad == 0.0 && std::strcmp(rMode.reason, "mode_switch") == 0);

				const auto rClampPos = EvaluateAxisLatch(AxisLatchInputs{ true, 100, false, 0.001, 0.1 });
				CHECK(rClampPos.allowed && std::abs(rClampPos.warpRad - kWarpLatchMaxRad) < 1e-9 &&
					std::strcmp(rClampPos.reason, "clamped") == 0);

				const auto rClampNeg = EvaluateAxisLatch(AxisLatchInputs{ true, 100, false, 0.001, -0.1 });
				CHECK(rClampNeg.allowed && std::abs(rClampNeg.warpRad - (-kWarpLatchMaxRad)) < 1e-9 &&
					std::strcmp(rClampNeg.reason, "clamped") == 0);

				const auto rOk = EvaluateAxisLatch(AxisLatchInputs{ true, 100, false, 0.001, -0.02 });
				CHECK(rOk.allowed && std::abs(rOk.warpRad - (-0.02)) < 1e-9 &&
					std::strcmp(rOk.reason, "ok") == 0);
			}

			// 10e. SoftReset preserves scales & mode, caps trust <= 5, clears m_recent; Reset clears all
			{
				AxisCalibrator cal;
				uint64_t tick = 4000;
				for (int i = 0; i < 20; ++i)
				{
					tick += 16;
					cal.Measure(25.0, 25.0 * 0.0010, false, tick);
				}
				for (int i = 0; i < 16; ++i)
				{
					tick += 16;
					cal.Measure(25.0, 25.0 * 0.00055, false, tick);
				}
				for (int i = 0; i < 12; ++i)
				{
					tick += 16;
					cal.Measure(25.0, 25.0 * 0.00055, false, tick);
				}
				CHECK(cal.Mode() == AxisMode::Aim);
				CHECK(cal.Trust() >= kTrustOn);
				CHECK(cal.RecentCount() == 4u);

				cal.SoftReset();
				CHECK(cal.Mode() == AxisMode::Aim);
				CHECK(cal.IsScaleKnown(AxisMode::Normal) && cal.IsScaleKnown(AxisMode::Aim));
				CHECK(std::abs(cal.Scale(AxisMode::Normal) - 0.0010) < 1e-6);
				CHECK(std::abs(cal.Scale(AxisMode::Aim) - 0.00055) < 1e-6);
				CHECK(cal.Trust() <= kSoftResetTrustCap);
				CHECK(cal.RecentCount() == 0u);

				cal.Reset();
				CHECK(cal.Mode() == AxisMode::Normal);
				CHECK(!cal.IsKnown());
				CHECK(!cal.IsScaleKnown(AxisMode::Normal) && !cal.IsScaleKnown(AxisMode::Aim));
				CHECK(cal.Scale(AxisMode::Normal) == 0.0 && cal.Scale(AxisMode::Aim) == 0.0);
				CHECK(cal.Trust() == 0);
				CHECK(cal.ModeSwitches() == 0u);
				CHECK(cal.RecentCount() == 0u);
			}

			// 10f. >100ms frame gap calls NoteGap (clears m_recent, keeps trust/scale), PerUnitFreezeMs & JSON latch counter reset
			{
				WarpProbeSession sess;
				double yaw = 0.0;
				const double pitch = 0.0;
				uint64_t tick = 6000;
				sess.ObserveFrame(buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0).data(), 0, 0, false, tick);

				for (int i = 0; i < 30; ++i)
				{
					tick += 16;
					const int64_t dx = (i % 3 == 0) ? 28 : ((i % 3 == 1) ? -22 : 32);
					yaw += static_cast<double>(dx) * 0.0011;
					sess.ObserveFrame(buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0).data(), dx, 0, false, tick);
				}
				CHECK(sess.YawCal().IsTrusted());
				CHECK(sess.YawCal().RecentCount() == 4u);
				const int trustBeforeGap = sess.YawCal().Trust();
				const double scaleBeforeGap = sess.YawCal().RawPerUnit();

				// Pause > kFrameGapMs (100ms): NoteGap clears m_recent, preserves trust & scale
				tick += 150;
				sess.ObserveFrame(buildRowMajorViewYUp(yaw, pitch, -1.0, -1.0, -1.0).data(), 0, 0, false, tick);
				CHECK(sess.YawCal().RecentCount() == 0u);
				CHECK(sess.YawCal().Trust() == trustBeforeGap);
				CHECK(std::abs(sess.YawCal().RawPerUnit() - scaleBeforeGap) < 1e-9);
				CHECK(sess.YawCal().PerUnitFreezeMs(tick) >= 150u);

				const std::string json1 = sess.FormatJson(tick);
				CHECK(json1.find("\"acc_trusted") == std::string::npos);
				CHECK(json1.find("\"mode_yaw\":\"normal\"") != std::string::npos);
				CHECK(json1.find("\"mode_pitch\":\"normal\"") != std::string::npos);
				CHECK(json1.find("\"scale_yaw_normal\":") != std::string::npos);
				CHECK(json1.find("\"scale_yaw_aim\":0.0000000") != std::string::npos);
				CHECK(json1.find("\"mode_switches\":0") != std::string::npos);
				CHECK(json1.find("\"latch_yaw_ok\":") != std::string::npos);
				// The camera follows the mouse in the same frame here (lag 0): nothing is left to warp, so no frame counts
				CHECK(json1.find("\"latch_yaw_ok\":0,") != std::string::npos);
				CHECK(json1.find("\"latch_pitch_untrusted\":") != std::string::npos);

				// Subsequent FormatJson with no new frames reports zeroed latch counters
				const std::string json2 = sess.FormatJson(tick);
				CHECK(json2.find("\"latch_yaw_ok\":0") != std::string::npos);
				CHECK(json2.find("\"latch_yaw_untrusted\":0") != std::string::npos);
				CHECK(json2.find("\"latch_pitch_untrusted\":0") != std::string::npos);
			}
		}
	}

	// v17r105: HookCreateComputePipelineState diagnostic counters & pso_hook JSON formatting
	{
		using namespace xefg_cuda_policy;
		CHECK(ExtractWhereModuleKey("dxgi.dll+0x155dbf 0x20") == "dxgi.dll");
		CHECK(ExtractWhereModuleKey("System32/d3d12.dll+0x1234 0x20") == "System32/d3d12.dll");
		CHECK(ExtractWhereModuleKey("unreadable") == "unreadable");

		std::vector<std::string> callers;
		CHECK(!AppendDistinctOtherCaller(callers, ""));
		CHECK(AppendDistinctOtherCaller(callers, "CONTROLResonant.exe+0x100 0x20"));
		// Same module at different RVA must be deduplicated
		CHECK(!AppendDistinctOtherCaller(callers, "CONTROLResonant.exe+0x200 0x20"));
		CHECK(AppendDistinctOtherCaller(callers, "d3d12.dll+0x400 0x20"));
		CHECK(AppendDistinctOtherCaller(callers, "dxgi.dll+0x800 0x20"));
		// Cap at kPsoHookMaxOtherCallers (3)
		CHECK(!AppendDistinctOtherCaller(callers, "extra.dll+0x900 0x20"));
		CHECK(callers.size() == kPsoHookMaxOtherCallers);
		CHECK(callers[0] == "CONTROLResonant.exe+0x100 0x20");
		CHECK(callers[1] == "d3d12.dll+0x400 0x20");
		CHECK(callers[2] == "dxgi.dll+0x800 0x20");

		PsoHookDiagnosticFields empty{};
		const std::string emptyJson = FormatPsoHookLogJson(empty);
		CHECK(emptyJson == "{\"calls\":0,\"provider_strict\":0,\"provider_layered\":0,\"other\":0,"
			"\"other_callers\":[],\"origin_provider_hits\":0,\"max_origin_frames\":-1,"
			"\"dp4a_coarse\":0,\"dp4a_refine\":0,\"dp4a_unet\":0,\"dot4_tagged\":0,"
			"\"stream_calls\":0,\"stream_compute\":0,\"stream_provider\":0,\"stream_refused\":0}");

		PsoHookDiagnosticFields pop{};
		pop.calls = 120;
		pop.providerStrict = 10;
		pop.providerLayered = 5;
		pop.other = 105;
		pop.otherCallers = { "d3d12.dll+0x10 0x20", "bad\"mod\\name+0x20 0x20" };
		pop.originProviderHits = 42;
		pop.maxOriginFrames = 19;
		pop.dp4aCoarse = 5;
		pop.dp4aRefine = 5;
		pop.dp4aUnet = 11;
		pop.dot4Tagged = 17;
		const std::string popJson = FormatPsoHookLogJson(pop);
		CHECK(popJson.find("\"calls\":120") != std::string::npos);
		CHECK(popJson.find("\"provider_strict\":10") != std::string::npos);
		CHECK(popJson.find("\"provider_layered\":5") != std::string::npos);
		CHECK(popJson.find("\"other\":105") != std::string::npos);
		CHECK(popJson.find("\"other_callers\":[\"d3d12.dll+0x10 0x20\",\"bad?mod?name+0x20 0x20\"]") != std::string::npos);
		CHECK(popJson.find("\"origin_provider_hits\":42") != std::string::npos);
		CHECK(popJson.find("\"max_origin_frames\":19") != std::string::npos);
		CHECK(popJson.find("\"dp4a_coarse\":5") != std::string::npos);
		CHECK(popJson.find("\"dp4a_refine\":5") != std::string::npos);
		CHECK(popJson.find("\"dp4a_unet\":11") != std::string::npos);
		CHECK(popJson.find("\"dot4_tagged\":17") != std::string::npos);
	}

	// v17r106: XEFG_RESIDENCY_PRIORITY policy + formatter
	{
		using namespace xefg_cuda_policy;
		{
			const auto r = ParseResidencyPriorityMode("");
			CHECK(r.valid && r.mode == ResidencyPriorityMode::Keep);
		}
		{
			const auto r = ParseResidencyPriorityMode("keep");
			CHECK(r.valid && r.mode == ResidencyPriorityMode::Keep);
		}
		{
			const auto r = ParseResidencyPriorityMode("  NORMAL\t");
			CHECK(r.valid && r.mode == ResidencyPriorityMode::Normal);
		}
		{
			const auto r = ParseResidencyPriorityMode("Skip");
			CHECK(r.valid && r.mode == ResidencyPriorityMode::Skip);
		}
		{
			const auto r = ParseResidencyPriorityMode("high");
			CHECK(!r.valid && r.mode == ResidencyPriorityMode::Keep);
		}
		{
			ResidencyPriorityDiagnosticFields f{};
			CHECK(FormatResidencyPriorityLogJson(f) ==
				"{\"mode\":\"keep\",\"calls\":0,\"objects\":0,\"high\":0,\"max_requested\":\"0x0\"}");
			f.mode = ResidencyPriorityMode::Normal;
			f.calls = 2;
			f.objects = 5;
			f.high = 5;
			f.maxRequested = kResidencyPriorityHigh;
			CHECK(FormatResidencyPriorityLogJson(f) ==
				"{\"mode\":\"normal\",\"calls\":2,\"objects\":5,\"high\":5,\"max_requested\":\"0xa0010000\"}");
		}
	}

	// v17r106: HostPresentWait bounded timer wait (no INFINITE)
	{
		CHECK(Pacing::HostWaitScheduler::ComputeBoundedTimerWaitMs(0) == 50u);
		CHECK(Pacing::HostWaitScheduler::ComputeBoundedTimerWaitMs(-1000) == 50u);
		CHECK(Pacing::HostWaitScheduler::ComputeBoundedTimerWaitMs(100000) == 260u); // 10ms + 250ms margin
		CHECK(Pacing::HostWaitScheduler::ComputeBoundedTimerWaitMs(1000000000LL) == 5000u); // clamped
	}

	// v17r106: StallWatchdog diagnostic policy + XEFG_TEST_FENCE_STALL_MS parser + formatter
	{
		using namespace StallWatchdog;
		CHECK(ParseTestFenceStallMs("") == 0u);
		CHECK(ParseTestFenceStallMs("0") == 0u);
		CHECK(ParseTestFenceStallMs(" 4500 ") == 4500u);
		CHECK(ParseTestFenceStallMs("abc") == 0u);
		CHECK(ParseTestFenceStallMs("99999999") == kMaxTestFenceStallMs);

		// In-call Evaluate < 2s -> no stall; >= 2s -> stall
		{
			StallSnapshot s{};
			s.activeStage = Stage::Evaluate;
			s.stageEnterMs = 1000;
			s.nowMs = 2999;
			CHECK(!EvaluateStall(s).shouldLog);
			s.nowMs = 3000;
			const auto d = EvaluateStall(s);
			CHECK(d.shouldLog && std::string(d.stage) == "evaluate" && d.elapsedMs == 2000u);
			s.alreadyLoggedThisStall = true;
			CHECK(!EvaluateStall(s).shouldLog);
		}
		// In-call Execute >= 2s -> stall
		{
			StallSnapshot s{};
			s.activeStage = Stage::Execute;
			s.stageEnterMs = 5000;
			s.nowMs = 7500;
			const auto d = EvaluateStall(s);
			CHECK(d.shouldLog && std::string(d.stage) == "execute" && d.elapsedMs == 2500u);
		}
		// Post-evaluate: >3s with mod fence pending -> stall; with fence done -> no stall
		{
			StallSnapshot s{};
			s.activeStage = Stage::Idle;
			s.lastEvalActivityMs = 1000;
			s.hasModFence = true;
			s.modFenceDone = false;
			s.nowMs = 3999;
			CHECK(!EvaluateStall(s).shouldLog);
			s.nowMs = 4000;
			const auto d = EvaluateStall(s);
			CHECK(d.shouldLog && std::string(d.stage) == "post_evaluate" && d.elapsedMs == 3000u);
			s.modFenceDone = true;
			const auto dn = EvaluateStall(s);
			CHECK(dn.shouldLog && std::string(dn.stage) == "no_evaluate" && dn.elapsedMs == 3000u);
			s.nowMs = 3999;
			CHECK(!EvaluateStall(s).shouldLog);
			s.nowMs = 4000;
			s.hasPendingGpuWait = true;
			const auto d2 = EvaluateStall(s);
			CHECK(d2.shouldLog && std::string(d2.stage) == "post_evaluate");
		}
		// JSON formatting
		{
			std::vector<PendingWaitInfo> waits;
			waits.push_back({ "fg_caller_direct_wait", 42u, 41u });
			const std::string j = FormatStallLogJson("post_evaluate", 3200u, false, waits, "cuda", "dxgi.dll+0x155dbf 0x20");
			CHECK(j == "{\"stage\":\"post_evaluate\",\"ms\":3200,\"mod_fence_done\":false,"
				"\"pending_waits\":[{\"site\":\"fg_caller_direct_wait\",\"target\":42,\"completed\":41}],"
				"\"route\":\"cuda\",\"wrapped\":\"dxgi.dll\"}");
			const std::string j2 = FormatStallLogJson("evaluate", 2100u, true, {}, "dxil", "");
			CHECK(j2 == "{\"stage\":\"evaluate\",\"ms\":2100,\"mod_fence_done\":true,"
				"\"pending_waits\":[],\"route\":\"dxil\",\"wrapped\":\"none\"}");
		}
	}

	// Tier 2 with a translucent interface: how much of the scene shows through it, by both real frames
	{
		using namespace HudTier;
		// 3x3 pixels of a scene that changes, under an interface that lets part of it through
		const auto texels = [](float through, const std::array<float, 3>& adds, float flicker, float scale, bool changes) {
			std::array<HudAlphaTexel, 9> t{};
			for (int i = 0; i < 9; ++i)
				for (int c = 0; c < 3; ++c)
				{
					const float before = scale * (0.2f + 0.05f * static_cast<float>((i * 5 + c * 3) % 7));
					const float now = changes ? scale * (0.45f - 0.04f * static_cast<float>((i * 3 + c) % 5)) : before;
					t[i].hudless[c] = now;
					t[i].hudlessBefore[c] = before;
					t[i].real[c] = adds[c] + through * now + flicker;
					t[i].realBefore[c] = adds[c] + through * before;
				}
			return t;
		};
		const auto throughOf = [](const std::array<HudAlphaTexel, 9>& t, bool scRgb, float* sure = nullptr) {
			HudAlphaSums s[9];
			for (int i = 0; i < 9; ++i) s[i] = SumHudAlpha(t[i], scRgb);
			if (sure) *sure = s[4].sure;
			return HudThrough(s);
		};
		// Opaque, a panel, a vignette and a glow, whatever color they have
		for (const float through : { 0.0f, 0.4f, 0.75f, 1.0f })
		{
			float sure = 0.0f;
			const float found = throughOf(texels(through, { 0.1f, 0.15f, 0.12f }, 0.0f, 1.0f, true), false, &sure);
			CHECK(std::fabs(found - through) < 0.02f && sure > 0.99f);
		}
		// The generated frame has the scene that it should have behind it
		{
			const auto t = texels(0.4f, { 0.1f, 0.15f, 0.12f }, 0.0f, 1.0f, true);
			const float found = throughOf(t, false);
			CHECK(std::fabs(BlendHudAlpha(t[4].real[0], t[4].hudless[0], 0.5f, found, 1.0f) - (0.1f + 0.4f * 0.5f)) < 0.005f);
			CHECK(std::fabs(BlendHudAlpha(0.8f, 0.2f, 0.5f, 0.0f, 1.0f) - 0.8f) < 1e-5f); // opaque: the picture's own
			CHECK(std::fabs(BlendHudAlpha(0.8f, 0.2f, 0.5f, 0.0f, 0.0f) - 0.5f) < 1e-5f); // no interface: the generated scene
		}
		// Nothing shows through one that changed by itself in the meantime, and nothing is known where the scene stands still
		CHECK(throughOf(texels(0.4f, { 0.1f, 0.15f, 0.12f }, 0.3f, 1.0f, true), false) == 0.0f);
		CHECK(throughOf(texels(0.4f, { 0.1f, 0.15f, 0.12f }, 0.0f, 1.0f, false), false) == 0.0f);
		// No interface: under 1.5/255
		{
			HudAlphaTexel t{ { 0.5f + 1.0f / 255.0f, 0.5f, 0.5f - 1.0f / 255.0f }, { 0.5f, 0.5f, 0.5f }, { 0.1f, 0.1f, 0.1f }, { 0.9f, 0.9f, 0.9f } };
			const auto s = SumHudAlpha(t);
			CHECK(s.sure == 0.0f && s.scene == 0.0f && s.both == 0.0f && s.picture == 0.0f);
		}
		// scRGB in linear light, dark and bright: by its square root what shows through isn't the same share, but near it
		for (const float scale : { 0.05f, 1.0f, 8.0f })
		{
			CHECK(throughOf(texels(0.0f, { 0.1f * scale, 0.1f * scale, 0.1f * scale }, 0.0f, scale, true), true) == 0.0f);
			const auto t = texels(0.5f, { 0.02f * scale, 0.02f * scale, 0.02f * scale }, 0.0f, scale, true);
			const float found = throughOf(t, true);
			const float generated = 0.5f * (t[4].hudless[1] + t[4].hudlessBefore[1]);
			const float want = 0.02f * scale + 0.5f * generated;
			CHECK(std::fabs(BlendHudAlpha(t[4].real[1], t[4].hudless[1], generated, found, 1.0f, true) - want) < 0.03f * want);
		}
		// Negative, not finite: still a number between 0 and 1
		{
			const float nanV = std::numeric_limits<float>::quiet_NaN(), infV = std::numeric_limits<float>::infinity();
			std::array<HudAlphaTexel, 9> t{};
			for (auto& x : t) x = { { nanV, infV, -infV }, { 0.5f, nanV, 2.0f }, { -0.1f, 0.5f, 3.0f }, { -0.2f, 0.1f, 2.5f } };
			for (const bool scRgb : { false, true })
			{
				const float found = throughOf(t, scRgb);
				CHECK(found >= 0.0f && found <= 1.0f);
				CHECK(std::isfinite(BlendHudAlpha(nanV, -infV, infV, found, 1.0f, scRgb)));
			}
			CHECK(BlendHudAlpha(-0.1f, -0.1f, -0.1f, 1.0f, 1.0f, true) < 0.0f && BlendHudAlpha(-0.1f, 0.0f, 0.0f, 1.0f, 1.0f) == 0.0f);
		}
		// H1 read-path and format gating
		{
			const auto off = EvaluateHudAlphaPlan(false, false, true, HudAlphaFormatKind::SdrUnorm, true, true, true);
			CHECK(!off.useAlpha && off.readMode == HudAlphaReadMode::Off && std::string(off.state) == "off");

			const auto sdrUav = EvaluateHudAlphaPlan(true, false, true, HudAlphaFormatKind::SdrUnorm, true, true, true);
			CHECK(sdrUav.useAlpha && !sdrUav.fp16ScRgb && sdrUav.readMode == HudAlphaReadMode::Uav &&
				std::string(HudAlphaReadModeName(sdrUav.readMode)) == "uav");

			const auto sdrCopy = EvaluateHudAlphaPlan(true, false, true, HudAlphaFormatKind::SdrUnorm, false, false, true);
			CHECK(sdrCopy.useAlpha && sdrCopy.readMode == HudAlphaReadMode::Copy &&
				std::string(HudAlphaReadModeName(sdrCopy.readMode)) == "copy" &&
				std::string(sdrCopy.reason) == "no_typed_uav_load");

			const auto scRgbUav = EvaluateHudAlphaPlan(true, false, true, HudAlphaFormatKind::Fp16ScRgb, true, true, true);
			CHECK(scRgbUav.useAlpha && scRgbUav.fp16ScRgb && scRgbUav.readMode == HudAlphaReadMode::Uav);

			const auto hdr10Pq = EvaluateHudAlphaPlan(true, false, true, HudAlphaFormatKind::Hdr10Pq, true, true, true);
			CHECK(hdr10Pq.useAlpha && !hdr10Pq.fp16ScRgb && hdr10Pq.readMode == HudAlphaReadMode::Uav);

			const auto oneFrame = EvaluateHudAlphaPlan(true, false, false, HudAlphaFormatKind::SdrUnorm, true, true, true);
			CHECK(!oneFrame.useAlpha && oneFrame.readMode == HudAlphaReadMode::Off &&
				std::string(oneFrame.state) == "fallback_binary" && std::string(oneFrame.reason) == "one_frame");

			const auto t3Matched = EvaluateHudAlphaPlan(true, true, true, HudAlphaFormatKind::SdrUnorm, true, true, true);
			CHECK(!t3Matched.useAlpha && std::string(t3Matched.reason) == "tone_matched_t3");

			const auto noRead = EvaluateHudAlphaPlan(true, false, true, HudAlphaFormatKind::SdrUnorm, false, false, false);
			CHECK(!noRead.useAlpha && noRead.readMode == HudAlphaReadMode::Off &&
				std::string(noRead.reason) == "no_read_path");
		}
	}

	// v17r109: ID3D12Device2::CreatePipelineState stream telemetry & XEFG_PSO_STREAM_ROUTE parser
	{
		using namespace xefg_cuda_policy;
		PsoHookDiagnosticFields sf{};
		sf.streamCalls = 42;
		sf.streamCompute = 30;
		sf.streamProvider = 25;
		sf.streamRefused = 2;
		const std::string sJson = FormatPsoHookLogJson(sf);
		CHECK(sJson.find("\"stream_calls\":42") != std::string::npos);
		CHECK(sJson.find("\"stream_compute\":30") != std::string::npos);
		CHECK(sJson.find("\"stream_provider\":25") != std::string::npos);
		CHECK(sJson.find("\"stream_refused\":2") != std::string::npos);

		{
			const auto r = ParsePsoStreamRouteEnabled("");
			CHECK(r.valid && r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("   \t ");
			CHECK(r.valid && r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("1");
			CHECK(r.valid && r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("  TRUE ");
			CHECK(r.valid && r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("on");
			CHECK(r.valid && r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("Yes");
			CHECK(r.valid && r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("0");
			CHECK(r.valid && !r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("  false\r\n");
			CHECK(r.valid && !r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("OFF");
			CHECK(r.valid && !r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("no");
			CHECK(r.valid && !r.enabled);
		}
		{
			const auto r = ParsePsoStreamRouteEnabled("maybe");
			CHECK(!r.valid && r.enabled);
		}
	}


	// v17r110 (X0): pso_role pass naming, ShaderPort key->family parsing, JSON formatting, and thread_local take/clear
	{
		using namespace xefg_cuda_policy;

		const uint8_t sampleBlob[] = { 0x44, 0x58, 0x42, 0x43, 0x10, 0x20, 0x30, 0x40 };
		const uint64_t h1 = ComputeShaderFnv1a64(sampleBlob, sizeof(sampleBlob));
		const uint64_t h2 = FallbackFlowScale::Fnv1a64(sampleBlob, sizeof(sampleBlob));
		CHECK(h1 == h2);
		CHECK(ComputeShaderFnv1a64(nullptr, 0u) == 0xCBF29CE484222325ull);

		const std::string autoName = FormatComputePassName(h1, 6108u);
		const uint32_t expectedH32 = static_cast<uint32_t>((h1 >> 32) ^ (h1 & 0xFFFFFFFFull));
		char expectedBuf[32]{};
		std::snprintf(expectedBuf, sizeof(expectedBuf), "cs_%u_%08x", 6108u, expectedH32);
		CHECK(autoName == expectedBuf);
		xefg_ab::PassNameTable passTable{};
		const uint16_t idx = passTable.Intern(h1, 6108u, nullptr);
		CHECK(idx != xefg_ab::PassNameTable::kInvalidIndex);
		CHECK(autoName == passTable.NameAt(idx));
		CHECK(FormatComputePassName(h1, 47728u, "aa016078") == "aa016078");
		CHECK(FormatComputePassName(h1, 6108u, "") == expectedBuf);

		CHECK(ParseShaderPortKeyFamily("351987654321") == 351);
		CHECK(ParseShaderPortKeyFamily("356001") == 356);
		CHECK(ParseShaderPortKeyFamily("342") == 342);
		CHECK(ParseShaderPortKeyFamily("") == -1);
		CHECK(ParseShaderPortKeyFamily("35") == -1);
		CHECK(ParseShaderPortKeyFamily("35a123") == -1);
		CHECK(ParseShaderPortKeyFamily("abc") == -1);

		// v17r116b: ShaderPortKeyMap lookup, overwrite, and 512-entry cap
		ShaderPortKeyMap keyMap{};
		ShaderPortBytecodeKey outKey{};
		CHECK(!keyMap.Lookup(0x1234ull, outKey));
		CHECK(!outKey.HasValue());
		keyMap.Record(0x1234ull, "35612345", ShaderPortKeySource::Miss, 4004u);
		CHECK(keyMap.Size() == 1u);
		CHECK(keyMap.Lookup(0x1234ull, outKey));
		CHECK(outKey.HasValue());
		CHECK(outKey.key == "35612345");
		CHECK(outKey.source == ShaderPortKeySource::Miss);
		CHECK(outKey.bytes == 4004u);
		// Overwrite same FNV on context recreation
		keyMap.Record(0x1234ull, "35699999", ShaderPortKeySource::Replaced, 5716u);
		CHECK(keyMap.Size() == 1u);
		CHECK(keyMap.Lookup(0x1234ull, outKey));
		CHECK(outKey.key == "35699999" && outKey.source == ShaderPortKeySource::Replaced && outKey.bytes == 5716u);
		// Fill to kMaxEntries (512): overwriting an existing entry must NOT clear, 513th distinct entry clears & inserts
		keyMap.Clear();
		for (uint64_t i = 0u; i < ShaderPortKeyMap::kMaxEntries; ++i)
			keyMap.Record(0x10000ull + i, "35100000", ShaderPortKeySource::Supplied, 1024u);
		CHECK(keyMap.Size() == ShaderPortKeyMap::kMaxEntries);
		keyMap.Record(0x10000ull, "35100001", ShaderPortKeySource::Supplied, 2048u);
		CHECK(keyMap.Size() == ShaderPortKeyMap::kMaxEntries);
		CHECK(keyMap.Lookup(0x10000ull, outKey) && outKey.key == "35100001" && outKey.bytes == 2048u);
		keyMap.Record(0x999999ull, "35446805", ShaderPortKeySource::Miss, 4004u);
		CHECK(keyMap.Size() == 1u);
		CHECK(!keyMap.Lookup(0x10000ull, outKey));
		CHECK(keyMap.Lookup(0x999999ull, outKey) && outKey.key == "35446805" && outKey.bytes == 4004u);

		auto& gMap = GlobalShaderPortKeyMap();
		gMap.Clear();
		gMap.Record(h1, "351999", ShaderPortKeySource::Supplied, 6108u);
		CHECK(gMap.Lookup(h1, outKey) && outKey.key == "351999" && outKey.source == ShaderPortKeySource::Supplied);
		gMap.Clear();

		PsoRoleLogFields missFields{};
		missFields.pass = "cs_6108_b5be1038";
		missFields.key = "35600001";
		missFields.family = ParseShaderPortKeyFamily(missFields.key);
		missFields.source = ShaderPortKeySource::Miss;
		missFields.matched = true;
		missFields.bytes = 6108u;
		CHECK(FormatPsoRoleLogJson(missFields) ==
			"{\"pass\":\"cs_6108_b5be1038\",\"key\":\"35600001\",\"family\":356,\"source\":\"miss\",\"match\":\"fnv\",\"bytes\":6108}");

		PsoRoleLogFields emptyFields{};
		emptyFields.pass = "cs_1024_deadbeef";
		emptyFields.bytes = 1024u;
		CHECK(FormatPsoRoleLogJson(emptyFields) ==
			"{\"pass\":\"cs_1024_deadbeef\",\"key\":\"\",\"family\":-1,\"source\":\"none\",\"match\":\"none\",\"bytes\":1024}");

		PsoRoleLogFields layerFields{};
		layerFields.pass = "aa016078";
		layerFields.key = "34500002";
		layerFields.family = ParseShaderPortKeyFamily(layerFields.key);
		layerFields.source = ShaderPortKeySource::Replaced;
		layerFields.matched = true;
		layerFields.bytes = 47728u;
		layerFields.layer = "aa016078";
		layerFields.layerFamily = "pool";
		CHECK(FormatPsoRoleLogJson(layerFields) ==
			"{\"pass\":\"aa016078\",\"key\":\"34500002\",\"family\":345,\"source\":\"replaced\",\"match\":\"fnv\",\"bytes\":47728,\"layer\":\"aa016078\",\"layer_family\":\"pool\"}");

		// v17r116b: XEFG_DUMP_PSO_BYTES parser & formatting
		CHECK(ParseDumpPsoBytesEnv("").count == 0u);
		CHECK(ParseDumpPsoBytesEnv("   , , ").count == 0u);
		CHECK(ParseDumpPsoBytesEnv("abc,0,-5,4294967296,4004x").count == 0u);
		{
			const auto c1 = ParseDumpPsoBytesEnv("4004");
			CHECK(c1.count == 1u && c1.Contains(4004u) && !c1.Contains(4000u) && !c1.Contains(0u));
		}
		{
			const auto c2 = ParseDumpPsoBytesEnv(" 4004 , 4008, 4004 , bad , 0 , 4012 ");
			CHECK(c2.count == 3u && c2.Contains(4004u) && c2.Contains(4008u) && c2.Contains(4012u));
		}
		{
			const auto cMax = ParseDumpPsoBytesEnv("1,2,3,4,5,6,7,8,9,10");
			CHECK(cMax.count == kMaxDumpPsoByteSizes);
			CHECK(cMax.Contains(1u) && cMax.Contains(8u) && !cMax.Contains(9u) && !cMax.Contains(10u));
		}
		CHECK(FormatPsoDumpFilename(4004u, 0x0123456789abcdefull) == "xefg_pso_4004_0123456789abcdef.dxil");
		CHECK(FormatPsoDumpLogJson(4004u, 0x0123456789abcdefull, "xefg_pso_4004_0123456789abcdef.dxil") ==
			"{\"bytes\":4004,\"fnv\":\"0123456789abcdef\",\"file\":\"xefg_pso_4004_0123456789abcdef.dxil\"}");

		// v17r116b: 4004B splat is log-only, NOT in IsKnownSplatByteSize
		CHECK(xefg_splat_policy::IsLogOnlySplatByteSize(4004u));
		CHECK(!xefg_splat_policy::IsLogOnlySplatByteSize(4000u));
		CHECK(!xefg_splat_policy::IsLogOnlySplatByteSize(4008u));
		CHECK(!xefg_splat_policy::IsKnownSplatByteSize(4004u));
	}


	// v17r110b: per-SplatKind padded splat readiness (switching model 16 -> 18 must disable HalfInputs when model 18 has no padded splat)
	{
		using namespace xefg_splat_policy;
		const uint32_t m16Only = SplatKindBit(SplatKind::MotionAwareInverted);
		CHECK(PaddedSplatReadyForModel(m16Only, kModelPorted16));
		CHECK(!PaddedSplatReadyForModel(m16Only, kModelDp4a18));

		// Model 16 ready -> HalfInputs allowed
		const auto d16 = ResolveHalfInputsAndPadSplat(
			1920u, 1080u, 1920u, 1080u, 1920u, 1080u,
			/*halfInputsRequested=*/true, PaddedSplatReadyForModel(m16Only, kModelPorted16), SplatPadOverride::Auto);
		CHECK(d16.runHalfInputs && d16.padSplat && !d16.deniedNoPaddedSplat);

		// Switch to Model 18 in the same session -> Model 18 has no padded splat, so HalfInputs MUST stay off
		const auto d18 = ResolveHalfInputsAndPadSplat(
			1920u, 1080u, 1920u, 1080u, 1920u, 1080u,
			/*halfInputsRequested=*/true, PaddedSplatReadyForModel(m16Only, kModelDp4a18), SplatPadOverride::Auto);
		CHECK(!d18.runHalfInputs && !d18.padSplat && d18.deniedNoPaddedSplat);

		// Model 18 ready alone does not mark Model 16 ready
		const uint32_t m18Only = SplatKindBit(SplatKind::Native4000);
		CHECK(PaddedSplatReadyForModel(m18Only, kModelDp4a18));
		CHECK(!PaddedSplatReadyForModel(m18Only, kModelPorted16));

		// Both ready -> both models ready
		const uint32_t both = m16Only | m18Only;
		CHECK(PaddedSplatReadyForModel(both, kModelPorted16));
		CHECK(PaddedSplatReadyForModel(both, kModelDp4a18));
	}

	// v17r112: C0 MfgCopiesPolicy, AbPolicy StageSlotIndex, adapter overlay_warning, FenceDone DEVICE_REMOVED, progressive parts
	{
		// 1. C0 MfgCopiesTracker & CompareTileRows
		xefg_mfg_copies::MfgCopiesTracker tr;
		tr.SetVerifyEnabled(false);
		xefg_mfg_copies::WindowSummary sum{};

		xefg_mfg_copies::EvalSample s1{};
		s1.frameIndex = 1u; s1.frameCount = 2u;
		s1.hasOutputReal = true; s1.outputRealPtr = 0x1000u; s1.backbufferPtr = 0x2000u;
		s1.hasOutput = true; s1.outputHasUav = true; s1.outputFormat = 24u;
		s1.outputRealHasUav = false; s1.outputRealFormat = 24u;
		s1.didOutputRealCopy = true; s1.didCaptureCopy = true; s1.didGeneratedCopy = true;
		CHECK(!tr.RecordEval(s1, 1000u, sum));
		CHECK(tr.PairOutputRealMatches(0x1000u, 0x2000u));
		CHECK(!tr.PairOutputRealMatches(0x1000u, 0x2001u));
		CHECK(!tr.PairOutputRealMatches(0x1001u, 0x2000u));

		xefg_mfg_copies::EvalSample s2 = s1;
		s2.frameIndex = 2u; s2.didCaptureCopy = false;
		CHECK(tr.RecordEval(s2, 11000u, sum));
		CHECK(sum.realFrames == 1u);
		CHECK(sum.evals == 2u);
		CHECK(sum.outRealIndexMask == 0x3u);
		CHECK(sum.laterOutRealCalls == 1u);
		CHECK(sum.outRealSamePtr == 1u);
		CHECK(sum.bbSamePtr == 1u);
		CHECK(sum.bothSamePtr == 1u);
		CHECK(sum.outputRealCopies == 2u);
		CHECK(sum.captureCopies == 1u);
		CHECK(sum.generatedCopies == 2u);
		const std::string jOff = xefg_mfg_copies::FormatSummaryJson(sum, "R10G10B10A2_UNORM", "R10G10B10A2_UNORM");
		CHECK(jOff.find("\"out_real_indices\":\"1,2\"") != std::string::npos);
		CHECK(jOff.find("\"both_same_ptr\":1") != std::string::npos);
		CHECK(jOff.find("\"verify\":\"off\"") != std::string::npos);

		// Verify ON formatting
		tr.SetVerifyEnabled(true);
		tr.RecordVerifyResult(true);
		tr.RecordVerifyResult(false);
		tr.RecordVerifySkipped();
		CHECK(!tr.RecordEval(s1, 12000u, sum));
		CHECK(tr.RecordEval(s2, 22000u, sum));
		const std::string jOn = xefg_mfg_copies::FormatSummaryJson(sum, "R10G10B10A2_UNORM", "R10G10B10A2_UNORM");
		CHECK(jOn.find("\"verify\":{\"samples\":2,\"same\":1,\"diff\":1,\"skipped\":1}") != std::string::npos);

		// CompareTileRows ignores row-pitch padding bytes and catches pixel diffs
		uint8_t bufA[16] = { 1, 2, 3, 4, 0xAA, 0xBB, 0xCC, 0xDD, 5, 6, 7, 8, 0x11, 0x22, 0x33, 0x44 };
		uint8_t bufB[16] = { 1, 2, 3, 4, 0x00, 0x00, 0x00, 0x00, 5, 6, 7, 8, 0xFF, 0xFF, 0xFF, 0xFF };
		CHECK(xefg_mfg_copies::CompareTileRows(bufA, bufB, 2u, 4u, 8u));
		bufB[10] = 99u;
		CHECK(!xefg_mfg_copies::CompareTileRows(bufA, bufB, 2u, 4u, 8u));
		CHECK(!xefg_mfg_copies::CompareTileRows(nullptr, bufB, 2u, 4u, 8u));
		CHECK(!xefg_mfg_copies::CompareTileRows(bufA, bufB, 2u, 8u, 4u));

		// 2. AbPolicy StageSlotIndex non-overlapping geometry
		const uint32_t lastPassEnd = xefg_ab::SlotIndex(1u, 0u, static_cast<int32_t>(xefg_ab::kMaxPassesPerExec - 1u), true);
		const uint32_t st0Start = xefg_ab::StageSlotIndex(1u, 0u, xefg_ab::StageSpan::OutputRealCopy, false);
		const uint32_t stLastEnd = xefg_ab::StageSlotIndex(1u, 0u, xefg_ab::StageSpan::GeneratedCopy, true);
		const uint32_t nextExecStart = xefg_ab::SlotIndex(1u, 1u, -1, false);
		CHECK(st0Start == lastPassEnd + 1u);
		CHECK(stLastEnd + 1u == nextExecStart);
		CHECK(xefg_ab::StageSlotIndex(15u, xefg_ab::kMaxExecsPerRealFrame - 1u, xefg_ab::StageSpan::GeneratedCopy, true) < xefg_ab::kTotalRingQueries);

		// 3. RealVendorPolicy::ShouldWarnRtssOnAmd (adapter-based)
		CHECK(!RealVendorPolicy::ShouldWarnRtssOnAmd(0x10DEu, true));  // NVIDIA dGPU + AMD iGPU DLL loaded -> NO warning
		CHECK(!RealVendorPolicy::ShouldWarnRtssOnAmd(0x8086u, true));  // Intel dGPU + AMD DLL -> NO warning
		CHECK(RealVendorPolicy::ShouldWarnRtssOnAmd(0x1002u, false));  // AMD adapter -> warn
		CHECK(RealVendorPolicy::ShouldWarnRtssOnAmd(0u, true));        // unknown adapter -> fallback to DLL check
		CHECK(!RealVendorPolicy::ShouldWarnRtssOnAmd(0u, false));

		// 4. FenceStatus DEVICE_REMOVED (UINT64_MAX) classification + StallWatchdog JSON
		CHECK(xefg_fence::ClassifyFenceDone(UINT64_MAX, 10u) == xefg_fence::FenceState::DeviceRemoved);
		CHECK(!xefg_fence::IsFenceCompleted(UINT64_MAX, 10u));
		CHECK(xefg_fence::IsFenceSafeToRetire(UINT64_MAX, 10u));
		CHECK(xefg_fence::ClassifyFenceDone(10u, 10u) == xefg_fence::FenceState::Completed);
		CHECK(xefg_fence::IsFenceCompleted(10u, 10u));
		CHECK(xefg_fence::IsFenceSafeToRetire(10u, 10u));
		CHECK(xefg_fence::ClassifyFenceDone(9u, 10u) == xefg_fence::FenceState::Pending);
		CHECK(!xefg_fence::IsFenceCompleted(9u, 10u));
		CHECK(!xefg_fence::IsFenceSafeToRetire(9u, 10u));
		const std::string stallDr = StallWatchdog::FormatStallLogJson("evaluate", 5000u, false, {}, "cuda", "none", true);
		CHECK(stallDr.find("\"mod_fence_done\":false") != std::string::npos);
		CHECK(stallDr.find("\"mod_fence_device_removed\":true") != std::string::npos);

		// 5. Progressive dp4a dot-port parts logging (1/3 -> 2/3 -> 3/3)
		CHECK(xefg_dp4a_perf::ShouldLogDp4aDotPortProgress(0u, true, 1u));
		CHECK(!xefg_dp4a_perf::ShouldLogDp4aDotPortProgress(1u, true, 1u));
		CHECK(xefg_dp4a_perf::ShouldLogDp4aDotPortProgress(1u, true, 2u));
		CHECK(xefg_dp4a_perf::ShouldLogDp4aDotPortProgress(2u, true, 3u));
		CHECK(!xefg_dp4a_perf::ShouldLogDp4aDotPortProgress(3u, true, 3u));
		CHECK(!xefg_dp4a_perf::ShouldLogDp4aDotPortProgress(0u, false, 3u));
	}

	// v17r113b: menu network-path policy while ActiveApi::Unknown (Idle) vs D3D12 / Vulkan
	{
		using Plugin::ActiveApi;
		using Plugin::Path;
		CHECK(!Plugin::MenuShouldResolvePath(ActiveApi::Unknown));
		CHECK(Plugin::MenuShouldResolvePath(ActiveApi::D3D12));
		CHECK(Plugin::MenuShouldResolvePath(ActiveApi::Vulkan));

		// Unknown backend (Idle): keep ALL 6 saved paths unchanged even when support flags are false/Unknown
		constexpr Path kAllPaths[] = {
			Path::XmxPort, Path::Cuda, Path::Fallback, Path::XmxNative, Path::Wmma, Path::Dp4aPerformance
		};
		for (Path p : kAllPaths)
		{
			CHECK(Plugin::ResolveMenuPath(p, ActiveApi::Unknown, 0x10DEu, false, false, false, true, false) == p);
			CHECK(Plugin::ResolveMenuPath(p, ActiveApi::Unknown, 0x1002u, false, false, false, true, false) == p);
			CHECK(Plugin::ResolveMenuPath(p, ActiveApi::Unknown, 0x8086u, false, false, false, true, false) == p);
		}
		// Unknown backend disabled mask: DP4A Performance & XMX (native) stay enabled; explicit Unsupported stays disabled
		CHECK(!Plugin::MenuPathDisabled(Path::Dp4aPerformance, ActiveApi::Unknown, true, false, false));
		CHECK(!Plugin::MenuPathDisabled(Path::XmxNative, ActiveApi::Unknown, true, false, false));
		CHECK(!Plugin::MenuPathDisabled(Path::XmxPort, ActiveApi::Unknown, true, true, true));
		CHECK(!Plugin::MenuPathDisabled(Path::Fallback, ActiveApi::Unknown, true, true, true));
		CHECK(Plugin::MenuPathDisabled(Path::Cuda, ActiveApi::Unknown, true, true, false));
		CHECK(Plugin::MenuPathDisabled(Path::Wmma, ActiveApi::Unknown, true, false, true));

		// D3D12 + DP4A Performance -> keeps DP4A Performance and stays enabled
		CHECK(Plugin::ResolveMenuPath(Path::Dp4aPerformance, ActiveApi::D3D12, 0x10DEu, false, false, false, true, false) == Path::Dp4aPerformance);
		CHECK(!Plugin::MenuPathDisabled(Path::Dp4aPerformance, ActiveApi::D3D12, true, true, true));

		// v17r114 / v17r114b: Vulkan DP4A Performance tri-state readiness + menu resolve/disabled
		using Plugin::VulkanDp4aPerfState;
		CHECK(!Plugin::VulkanDp4aPerfReady(false, false));
		CHECK(!Plugin::VulkanDp4aPerfReady(true, false));
		CHECK(!Plugin::VulkanDp4aPerfReady(false, true));
		CHECK(Plugin::VulkanDp4aPerfReady(true, true));
		CHECK(Plugin::VulkanDp4aPerfStateFor(false, false) == VulkanDp4aPerfState::Unavailable);
		CHECK(Plugin::VulkanDp4aPerfStateFor(true, false) == VulkanDp4aPerfState::Unavailable);
		CHECK(Plugin::VulkanDp4aPerfStateFor(true, true) == VulkanDp4aPerfState::Ready);

		// Vulkan + Unknown (window before first xvk::CreateDevice): do NOT overwrite saved DP4A Performance or grey it out
		CHECK(Plugin::ResolveMenuPath(Path::Dp4aPerformance, ActiveApi::Vulkan, 0x1002u, false, false, false, true, false, VulkanDp4aPerfState::Unknown) == Path::Dp4aPerformance);
		CHECK(Plugin::ResolveMenuPath(Path::Dp4aPerformance, ActiveApi::Vulkan, 0x10DEu, false, false, false, true, false, VulkanDp4aPerfState::Unknown) == Path::Dp4aPerformance);
		CHECK(!Plugin::MenuPathDisabled(Path::Dp4aPerformance, ActiveApi::Vulkan, true, true, true, VulkanDp4aPerfState::Unknown));

		// Vulkan + Unavailable -> falls back to Fallback (DP4a) and greys out DP4A Performance
		CHECK(Plugin::ResolveMenuPath(Path::Dp4aPerformance, ActiveApi::Vulkan, 0x10DEu, false, false, false, true, false, VulkanDp4aPerfState::Unavailable) == Path::Fallback);
		CHECK(Plugin::MenuPathDisabled(Path::Dp4aPerformance, ActiveApi::Vulkan, true, false, false, VulkanDp4aPerfState::Unavailable));

		// Vulkan + Ready -> keeps DP4A Performance and stays enabled
		CHECK(Plugin::ResolveMenuPath(Path::Dp4aPerformance, ActiveApi::Vulkan, 0x1002u, false, false, false, true, false, VulkanDp4aPerfState::Ready) == Path::Dp4aPerformance);
		CHECK(Plugin::ResolveMenuPath(Path::Dp4aPerformance, ActiveApi::Vulkan, 0x10DEu, false, false, false, true, false, VulkanDp4aPerfState::Ready) == Path::Dp4aPerformance);
		CHECK(!Plugin::MenuPathDisabled(Path::Dp4aPerformance, ActiveApi::Vulkan, true, true, true, VulkanDp4aPerfState::Ready));

		// Vulkan RDNA 2 Auto stays off until V6 (must NOT auto-pick DP4A Performance on Vulkan, still does on D3D12)
		CHECK(Plugin::ResolveMenuPath(Path::XmxNative, ActiveApi::Vulkan, 0x1002u, false, false, false, true, true, VulkanDp4aPerfState::Ready) == Path::XmxPort);
		CHECK(Plugin::ResolveMenuPath(Path::XmxNative, ActiveApi::Vulkan, 0x1002u, false, false, false, false, true, VulkanDp4aPerfState::Ready) == Path::Fallback);
		CHECK(Plugin::ResolveMenuPath(Path::XmxNative, ActiveApi::D3D12, 0x1002u, false, false, false, true, true, VulkanDp4aPerfState::Unavailable) == Path::Dp4aPerformance);

		// D3D12 + CUDA unsupported -> falls back to XMX Port; WMMA unsupported -> XMX Port; XMX native on non-Intel -> vendor chain
		CHECK(Plugin::ResolveMenuPath(Path::Cuda, ActiveApi::D3D12, 0x10DEu, false, false, false, true, false) == Path::XmxPort);
		CHECK(Plugin::MenuPathDisabled(Path::Cuda, ActiveApi::D3D12, true, true, false));
		CHECK(Plugin::ResolveMenuPath(Path::Wmma, ActiveApi::D3D12, 0x1002u, false, false, false, true, false) == Path::XmxPort);
		CHECK(Plugin::ResolveMenuPath(Path::XmxNative, ActiveApi::D3D12, 0x10DEu, false, true, false, true, false) == Path::Cuda);
		CHECK(Plugin::MenuPathDisabled(Path::XmxNative, ActiveApi::D3D12, true, false, false));
	}

	// ---- v17r116 (V2): Vulkan DP4A xvk policy, dual binding maps, SPIR-V reflection, manifest, DotSupport & In64Small ----
	{
		using namespace VulkanDp4aPolicy;

		// 1. SPIR-V magic detection & DXBC magic detection
		const uint32_t validSpv[5] = { kSpirvMagic, 0x00010600u, 0u, 1u, 0u };
		const uint32_t dxilHdr[5] = { kDxbcMagic, 0u, 0u, 0u, 0u };
		CHECK(IsRawSpirvBytecode(validSpv, sizeof(validSpv)));
		CHECK(!IsRawSpirvBytecode(validSpv, 16u));         // < 20 bytes
		CHECK(!IsRawSpirvBytecode(validSpv, 22u));         // not multiple of 4
		CHECK(!IsRawSpirvBytecode(dxilHdr, sizeof(dxilHdr)));
		CHECK(!IsRawSpirvBytecode(nullptr, 20u));
		CHECK(IsDxbcBlob(dxilHdr, 32u));
		CHECK(!IsDxbcBlob(validSpv, 32u));
		CHECK(!IsDxbcBlob(dxilHdr, 16u));

		// 2. Root descriptor offset alignment check
		{
			const auto a0 = CheckRootOffsetAlignment(0u, 4096u, 16u);
			CHECK(a0.ok && a0.range == 4096u);
			const auto a1 = CheckRootOffsetAlignment(256u, 4096u, 64u);
			CHECK(a1.ok && a1.range == 3840u);
			const auto badAlign = CheckRootOffsetAlignment(12u, 4096u, 16u);
			CHECK(!badAlign.ok && std::string_view(badAlign.reason) == "misaligned_offset");
			const auto badRange = CheckRootOffsetAlignment(4096u, 4096u, 16u);
			CHECK(!badRange.ok && std::string_view(badRange.reason) == "offset_out_of_range");
			const auto zeroSize = CheckRootOffsetAlignment(0u, 0u, 16u);
			CHECK(!zeroSize.ok && std::string_view(zeroSize.reason) == "offset_out_of_range");
		}

		// 3. BindingScheme::RootParamIndex across all 6 V1 .rs root signatures
		auto makeRsBase = [](bool unet) {
			std::vector<RootParamSpec> ps;
			RootParamSpec rc{}; rc.kind = RootParamKind::RootConstants; rc.num32 = 12u;
			ps.push_back(rc);
			RootParamSpec u1{}; u1.kind = RootParamKind::RootUav; u1.shaderRegister = 1u;
			ps.push_back(u1);
			RootParamSpec t1{}; t1.kind = RootParamKind::RootSrv; t1.shaderRegister = 1u;
			ps.push_back(t1);
			RootParamSpec t2{}; t2.kind = RootParamKind::RootSrv; t2.shaderRegister = 2u;
			ps.push_back(t2);
			if (unet) {
				RootParamSpec t3{}; t3.kind = RootParamKind::RootSrv; t3.shaderRegister = 3u;
				ps.push_back(t3);
			}
			RootParamSpec u0{}; u0.kind = RootParamKind::RootUav; u0.shaderRegister = 0u;
			ps.push_back(u0);
			return ps;
		};
		auto makeTable = [](RangeKind kind, uint32_t reg) {
			RootParamSpec t{}; t.kind = RootParamKind::DescriptorTable;
			t.ranges.push_back({ kind, 1u, reg, 0u, 0u });
			return t;
		};

		// 3a. rs_conv_dot: bindings 1..4 (StorageBuffer), param 0 = push constants (48B)
		{
			auto ps = makeRsBase(false);
			std::vector<SpirvBinding> sb = {
				{1u, DescriptorType::StorageBuffer},
				{2u, DescriptorType::StorageBuffer},
				{3u, DescriptorType::StorageBuffer},
				{4u, DescriptorType::StorageBuffer},
			};
			const auto m = BuildBindingMap(BindingScheme::RootParamIndex, ps, {}, sb, 36u);
			CHECK(m.ok && m.constantsParameter == 0 && m.pushConstantBytes == 48u);
			CHECK(m.rootDescriptors.size() == 4u && m.ranges.empty());
			CHECK(m.rootDescriptors[0].parameter == 1u && m.rootDescriptors[0].binding == 1u && m.rootDescriptors[0].isUav);
			CHECK(m.rootDescriptors[1].parameter == 2u && m.rootDescriptors[1].binding == 2u && !m.rootDescriptors[1].isUav);
			CHECK(m.rootDescriptors[3].parameter == 4u && m.rootDescriptors[3].binding == 4u && m.rootDescriptors[3].isUav);
		}
		// 3b. rs_unet_base: bindings 1..5
		{
			auto ps = makeRsBase(true);
			std::vector<SpirvBinding> sb = {
				{1u, DescriptorType::StorageBuffer}, {2u, DescriptorType::StorageBuffer},
				{3u, DescriptorType::StorageBuffer}, {4u, DescriptorType::StorageBuffer},
				{5u, DescriptorType::StorageBuffer},
			};
			const auto m = BuildBindingMap(BindingScheme::RootParamIndex, ps, {}, sb, 48u);
			CHECK(m.ok && m.rootDescriptors.size() == 5u && m.ranges.empty());
		}
		// 3c. rs_unet_in_tex (IN_TEX=1): binding 1 unused/skipped, binding 6 = SampledImage (t4)
		{
			auto ps = makeRsBase(true);
			ps.push_back(makeTable(RangeKind::Srv, 4u));
			std::vector<SpirvBinding> sb = {
				{2u, DescriptorType::StorageBuffer}, {3u, DescriptorType::StorageBuffer},
				{4u, DescriptorType::StorageBuffer}, {5u, DescriptorType::StorageBuffer},
				{6u, DescriptorType::SampledImage},
			};
			const auto m = BuildBindingMap(BindingScheme::RootParamIndex, ps, {}, sb, 48u);
			CHECK(m.ok && m.rootDescriptors.size() == 4u && m.ranges.size() == 1u);
			CHECK(m.rootDescriptors[0].binding == 2u); // binding 1 cleanly skipped
			CHECK(m.ranges[0].parameter == 6u && m.ranges[0].binding == 6u && m.ranges[0].type == DescriptorType::SampledImage);
		}
		// 3d. rs_unet_up (UP=1): binding 6 = RootUav (u2, SkipBuffer)
		{
			auto ps = makeRsBase(true);
			RootParamSpec u2{}; u2.kind = RootParamKind::RootUav; u2.shaderRegister = 2u;
			ps.push_back(u2);
			std::vector<SpirvBinding> sb = {
				{1u, DescriptorType::StorageBuffer}, {2u, DescriptorType::StorageBuffer},
				{3u, DescriptorType::StorageBuffer}, {4u, DescriptorType::StorageBuffer},
				{5u, DescriptorType::StorageBuffer}, {6u, DescriptorType::StorageBuffer},
			};
			const auto m = BuildBindingMap(BindingScheme::RootParamIndex, ps, {}, sb, 48u);
			CHECK(m.ok && m.rootDescriptors.size() == 6u && m.rootDescriptors[5].binding == 6u);
		}
		// 3e. rs_unet_out_tex (OUT_TEX=1, no UP): binding 5 unused/skipped, binding 6 = StorageImage (u3)
		{
			auto ps = makeRsBase(true);
			ps.push_back(makeTable(RangeKind::Uav, 3u));
			std::vector<SpirvBinding> sb = {
				{1u, DescriptorType::StorageBuffer}, {2u, DescriptorType::StorageBuffer},
				{3u, DescriptorType::StorageBuffer}, {4u, DescriptorType::StorageBuffer},
				{6u, DescriptorType::StorageImage},
			};
			const auto m = BuildBindingMap(BindingScheme::RootParamIndex, ps, {}, sb, 48u);
			CHECK(m.ok && m.rootDescriptors.size() == 4u && m.ranges.size() == 1u);
			CHECK(m.ranges[0].parameter == 6u && m.ranges[0].binding == 6u && m.ranges[0].type == DescriptorType::StorageImage);
		}
		// 3f. rs_unet_skip_tex_out_tex (SKIP_TEX=1 & OUT_TEX=1): binding 5 skipped, binding 6 = SampledImage, binding 7 = StorageImage
		{
			auto ps = makeRsBase(true);
			ps.push_back(makeTable(RangeKind::Srv, 4u));
			ps.push_back(makeTable(RangeKind::Uav, 3u));
			std::vector<SpirvBinding> sb = {
				{1u, DescriptorType::StorageBuffer}, {2u, DescriptorType::StorageBuffer},
				{3u, DescriptorType::StorageBuffer}, {4u, DescriptorType::StorageBuffer},
				{6u, DescriptorType::SampledImage},  {7u, DescriptorType::StorageImage},
			};
			const auto m = BuildBindingMap(BindingScheme::RootParamIndex, ps, {}, sb, 48u);
			CHECK(m.ok && m.rootDescriptors.size() == 4u && m.ranges.size() == 2u);
			CHECK(m.ranges[0].parameter == 6u && m.ranges[0].binding == 6u);
			CHECK(m.ranges[1].parameter == 7u && m.ranges[1].binding == 7u);
		}

		// 4. BindingScheme::ClassBase with root SRV/UAV/CBV + descriptor table (non-conv dxc -spirv shaders)
		{
			std::vector<RootParamSpec> ps;
			RootParamSpec rc{}; rc.kind = RootParamKind::RootConstants; rc.num32 = 8u;
			ps.push_back(rc);
			RootParamSpec u1{}; u1.kind = RootParamKind::RootUav; u1.shaderRegister = 1u; // binding 64 + 1 = 65
			ps.push_back(u1);
			RootParamSpec t1{}; t1.kind = RootParamKind::RootSrv; t1.shaderRegister = 1u; // binding 0 + 1 = 1
			ps.push_back(t1);
			RootParamSpec b0{}; b0.kind = RootParamKind::RootCbv; b0.shaderRegister = 0u; // binding 128 + 0 = 128
			ps.push_back(b0);
			ps.push_back(makeTable(RangeKind::Srv, 0u)); // binding 0 (SampledImage)

			std::vector<SpirvBinding> sb = {
				{0u, DescriptorType::SampledImage},
				{1u, DescriptorType::StorageBuffer},
				{65u, DescriptorType::StorageBuffer},
				{128u, DescriptorType::UniformBuffer},
			};
			const auto m = BuildBindingMap(BindingScheme::ClassBase, ps, {}, sb, 32u);
			CHECK(m.ok && m.rootDescriptors.size() == 3u && m.ranges.size() == 1u);
			CHECK(m.rootDescriptors[0].parameter == 1u && m.rootDescriptors[0].binding == 65u && m.rootDescriptors[0].isUav);
			CHECK(m.rootDescriptors[1].parameter == 2u && m.rootDescriptors[1].binding == 1u && !m.rootDescriptors[1].isUav);
			CHECK(m.rootDescriptors[2].parameter == 3u && m.rootDescriptors[2].binding == 128u && m.rootDescriptors[2].type == DescriptorType::UniformBuffer);
			CHECK(m.ranges[0].parameter == 4u && m.ranges[0].binding == 0u);

			// Nonzero space on root descriptor must fail
			ps[1].space = 1u;
			const auto badSpace = BuildBindingMap(BindingScheme::ClassBase, ps, {}, sb, 32u);
			CHECK(!badSpace.ok && badSpace.error == "nonzero_root_descriptor_space");
		}

		// 5. InspectSpirvInterface on a minimal synthetic SPIR-V module
		{
			auto op = [](uint16_t code, uint16_t words) -> uint32_t { return (uint32_t(words) << 16) | code; };
			std::vector<uint32_t> spv = {
				kSpirvMagic, 0x00010600u, 0u, 20u, 0u,
				// OpDecorate %10 DescriptorSet 0; OpDecorate %10 Binding 1
				op(71, 4), 10u, 34u, 0u,
				op(71, 4), 10u, 33u, 1u,
				// OpDecorate %11 Binding 6
				op(71, 4), 11u, 33u, 6u,
				// OpTypeStruct %1; OpTypePointer %2 StorageBuffer(12) %1; OpVariable %2 %10 StorageBuffer(12)
				op(30, 2), 1u,
				op(32, 4), 2u, 12u, 1u,
				op(59, 4), 2u, 10u, 12u,
				// OpTypeImage %3 (sampled=1 -> SampledImage); OpTypePointer %4 UniformConstant(0) %3; OpVariable %4 %11 UniformConstant(0)
				op(25, 9), 3u, 1u, 1u, 0u, 0u, 0u, 1u, 0u,
				op(32, 4), 4u, 0u, 3u,
				op(59, 4), 4u, 11u, 0u,
				// OpTypePointer %5 PushConstant(9) %1; OpVariable %5 %12 PushConstant(9)
				op(32, 4), 5u, 9u, 1u,
				op(59, 4), 5u, 12u, 9u,
				// The same as %3 with layers (Arrayed 1), at binding 64
				op(71, 4), 13u, 33u, 64u,
				op(25, 9), 6u, 1u, 1u, 0u, 1u, 0u, 2u, 0u,
				op(32, 4), 7u, 0u, 6u,
				op(59, 4), 7u, 13u, 0u,
			};
			const auto iface = InspectSpirvInterface(spv.data(), spv.size());
			CHECK(iface.valid && iface.hasPushConstant && iface.bindings.size() == 3u);
			CHECK(!iface.bindings[1].arrayed && iface.bindings[2].arrayed && iface.bindings[2].binding == 64u && iface.bindings[2].type == DescriptorType::StorageImage);
			CHECK(iface.bindings[0].binding == 1u && iface.bindings[0].type == DescriptorType::StorageBuffer);
			CHECK(iface.bindings[1].binding == 6u && iface.bindings[1].type == DescriptorType::SampledImage);
		}

		// 6. ParseDp4aManifestJson (valid + path traversal rejection + bad schema)
		{
			const std::string shaA(64, 'a');
			const std::string shaB(64, 'b');
			const std::string shaC(64, 'c');
			const std::string shaD(64, 'd');
			const std::string goodJson =
				"{\"schema_version\":1,"
				"\"root_signatures\":[{\"file\":\"rs_conv_dot.rs\",\"sha256\":\"" + shaA + "\",\"bytes\":128}],"
				"\"spv_files\":{\"PortConvDot32In64Small.spv\":{\"sha256\":\"" + shaB + "\",\"bytes\":2048,\"lanes\":32,\"rs_file\":\"rs_conv_dot.rs\"}},"
				"\"variants\":{\"PortConvDot32In64Small\":{\"file\":\"PortConvDot32In64Small.spv\",\"rs_file\":\"rs_conv_dot.rs\",\"lanes\":32}},"
				"\"non_conv\":[{\"name\":\"PortCoarseIn\",\"file\":\"PortCoarseIn.spv\",\"dxil_sha256\":\"" + shaC + "\",\"spv_sha256\":\"" + shaD + "\",\"bytes\":1024}]}";
			Dp4aManifest m;
			std::string err;
			CHECK(ParseDp4aManifestJson(goodJson, m, err));
			CHECK(m.schemaVersion == 1u && m.rootSignatures.size() == 1u && m.spvFiles.size() == 1u && m.variants.size() == 1u && m.nonConv.size() == 1u);

			// Path traversal must be rejected
			const std::string badPath =
				"{\"schema_version\":1,"
				"\"root_signatures\":[{\"file\":\"../evil.rs\",\"sha256\":\"" + shaA + "\",\"bytes\":128}],"
				"\"spv_files\":{},\"variants\":{},\"non_conv\":[]}";
			CHECK(!ParseDp4aManifestJson(badPath, m, err));
			CHECK(!ParseDp4aManifestJson("{\"schema_version\":2}", m, err));
		}

		// 7. ResolveVulkanDotSupport (RDNA 2 Preferred wave32, GFX11+ Usable wave64, payload/self-test fallback, env precedence)
		{
			VulkanDotSupportInput base{};
			base.hasDevice = true;
			base.dot4x8SignedAccelerated = true;
			base.subgroupSizeControl = true;
			base.computeFullSubgroups = true;
			base.requiredSubgroupComputeStage = true;
			base.minSubgroupSize = 32u;
			base.maxSubgroupSize = 64u;
			base.vendorId = xefg_dp4a_perf::kVendorAmd;
			base.amdArch = VulkanPolicy::AmdArch::Rdna2;
			base.payloadReady = true;
			base.selfTestState = SelfTestState::Passed;

			const auto rdna2 = ResolveVulkanDotSupport(base);
			CHECK(rdna2.level == xefg_dp4a_perf::DotSupportLevel::Preferred && rdna2.waveSize == 32u);

			// Missing payload -> None (graceful fallback)
			auto noPayload = base;
			noPayload.payloadReady = false;
			CHECK(ResolveVulkanDotSupport(noPayload).level == xefg_dp4a_perf::DotSupportLevel::None);

			// Self-test failed -> None
			auto badSelfTest = base;
			badSelfTest.selfTestState = SelfTestState::Failed;
			CHECK(ResolveVulkanDotSupport(badSelfTest).level == xefg_dp4a_perf::DotSupportLevel::None);

			// Missing subgroup control -> None
			auto noSub = base;
			noSub.computeFullSubgroups = false;
			CHECK(ResolveVulkanDotSupport(noSub).level == xefg_dp4a_perf::DotSupportLevel::None);

			// GFX11+ (RDNA 3 / RDNA 4) -> Usable + wave64 default
			auto rdna3 = base;
			rdna3.amdArch = VulkanPolicy::AmdArch::Rdna3;
			const auto d3 = ResolveVulkanDotSupport(rdna3);
			CHECK(d3.level == xefg_dp4a_perf::DotSupportLevel::Usable && d3.waveSize == 64u);

			// NVIDIA -> Usable + wave32 default
			auto nv = base;
			nv.vendorId = 0x10DEu;
			nv.amdArch = VulkanPolicy::AmdArch::Unknown;
			nv.minSubgroupSize = 32u; nv.maxSubgroupSize = 32u;
			const auto dnv = ResolveVulkanDotSupport(nv);
			CHECK(dnv.level == xefg_dp4a_perf::DotSupportLevel::Usable && dnv.waveSize == 32u);

			// Env overrides: XEFG_DOT_PORT=0 disables RDNA 2; XEFG_DOT_PORT=1 forces Preferred; invalid primary blocks alias
			auto envOff = base;
			envOff.primaryEnv = "0";
			envOff.aliasEnv = "1";
			CHECK(ResolveVulkanDotSupport(envOff).level == xefg_dp4a_perf::DotSupportLevel::None);

			auto envForce = nv;
			envForce.aliasEnv = "1";
			CHECK(ResolveVulkanDotSupport(envForce).level == xefg_dp4a_perf::DotSupportLevel::Preferred);

			auto envInvalidBlocksAlias = base;
			envInvalidBlocksAlias.primaryEnv = "maybe";
			envInvalidBlocksAlias.aliasEnv = "0";
			const auto dinv = ResolveVulkanDotSupport(envInvalidBlocksAlias);
			CHECK(dinv.level == xefg_dp4a_perf::DotSupportLevel::Preferred && dinv.envInvalid);

			// DLSSG_TO_XEFG_DOT_WAVE override
			auto envWave = base;
			envWave.waveEnv = "64";
			CHECK(ResolveVulkanDotSupport(envWave).waveSize == 64u);
		}

		// 8. In64Small deterministic self-test CPU reference & comparator
		{
			const auto tc = In64SmallTest::BuildDeterministicCase();
			CHECK(tc.input.size() == In64SmallTest::kInputDwords);
			CHECK(tc.weights.size() == In64SmallTest::kWeightDwords);
			CHECK(tc.params.size() == In64SmallTest::kParamDwords);
			CHECK(tc.expectedOut.size() == In64SmallTest::kOutputDwords);
			const auto okCmp = In64SmallTest::CompareOutput(tc.expectedOut.data(), tc.expectedOut.size(), tc.expectedOut);
			CHECK(okCmp.ok && okCmp.checkedWords == 256u && okCmp.mismatches == 0u);

			auto corrupted = tc.expectedOut;
			const uint32_t probeIdx = (1u * In64SmallTest::kWP + 1u) * 4u;
			corrupted[probeIdx] ^= 0x00000001u;
			const auto badCmp = In64SmallTest::CompareOutput(corrupted.data(), corrupted.size(), tc.expectedOut);
			CHECK(!badCmp.ok && badCmp.mismatches == 1u && badCmp.firstMismatchWord == probeIdx);
		}
	}

	// v17r117 (C1a): MFG direct-write to game output at frameIndex == 1 policy + telemetry
	{
		using namespace VulkanPolicy;
		CHECK(ParseMfgDirectOutputEnv("") == MfgDirectEnvMode::Unset);
		CHECK(ParseMfgDirectOutputEnv("1") == MfgDirectEnvMode::On);
		CHECK(ParseMfgDirectOutputEnv("true") == MfgDirectEnvMode::On);
		CHECK(ParseMfgDirectOutputEnv("ON") == MfgDirectEnvMode::On);
		CHECK(ParseMfgDirectOutputEnv("0") == MfgDirectEnvMode::Off);
		CHECK(ParseMfgDirectOutputEnv("false") == MfgDirectEnvMode::Off);
		CHECK(ParseMfgDirectOutputEnv("OFF") == MfgDirectEnvMode::Off);
		CHECK(ParseMfgDirectOutputEnv("maybe") == MfgDirectEnvMode::Unset);

		MfgDirectInput okIn{};
		okIn.frameCount = 2u; // 3x MFG
		okIn.frameIndex = 1u;
		okIn.envMode = MfgDirectEnvMode::On;
		okIn.defaultEnabled = false;
		okIn.allowDirectModel = true;
		okIn.useVulkanWmma = false;
		okIn.customInterpTime = false;
		okIn.useIntelDirectBridge = false;
		okIn.hasOutput = true;
		okIn.outputHasUav = true;
		okIn.outputSampleCount1 = true;
		okIn.outputLayoutUnknown = true;
		okIn.formatMatches = true;
		okIn.hudUavCompat = true;
		okIn.sizeMatchesSlot1 = true;
		okIn.aliasesOutputReal = false;
		okIn.aliasesOtherResource = false;
		okIn.strictSubrect = false;

		const auto dOk = ShouldUseMfgDirectFirst(okIn);
		CHECK(dOk.use && std::strcmp(dOk.reason, "ok") == 0);

		// C1b default-on behavior + explicit env=0 disable
		{
			auto c1b = okIn;
			c1b.envMode = MfgDirectEnvMode::Unset;
			c1b.defaultEnabled = true;
			const auto d = ShouldUseMfgDirectFirst(c1b);
			CHECK(d.use && std::strcmp(d.reason, "ok") == 0);

			c1b.envMode = MfgDirectEnvMode::Off;
			const auto dOff = ShouldUseMfgDirectFirst(c1b);
			CHECK(!dOff.use && std::strcmp(dOff.reason, "env_off") == 0);
		}

		// 2x (frameCount == 1) and later MFG frameIndex (> 1) -> not_mfg_first
		{
			auto in2x = okIn;
			in2x.frameCount = 1u;
			const auto d = ShouldUseMfgDirectFirst(in2x);
			CHECK(!d.use && std::strcmp(d.reason, "not_mfg_first") == 0);

			auto inIdx2 = okIn;
			inIdx2.frameIndex = 2u;
			const auto d2 = ShouldUseMfgDirectFirst(inIdx2);
			CHECK(!d2.use && std::strcmp(d2.reason, "not_mfg_first") == 0);
		}

		// All 11 failure reasons
		auto checkFail = [&](auto mutator, const char* expectedReason) {
			auto in = okIn;
			mutator(in);
			const auto d = ShouldUseMfgDirectFirst(in);
			CHECK(!d.use && std::strcmp(d.reason, expectedReason) == 0);
		};
		checkFail([](MfgDirectInput& i) { i.envMode = MfgDirectEnvMode::Unset; i.defaultEnabled = false; }, "env_off");
		checkFail([](MfgDirectInput& i) { i.allowDirectModel = false; }, "model_disallowed");
		checkFail([](MfgDirectInput& i) { i.useVulkanWmma = true; }, "vk_wmma");
		checkFail([](MfgDirectInput& i) { i.customInterpTime = true; }, "custom_interp");
		checkFail([](MfgDirectInput& i) { i.useIntelDirectBridge = true; }, "intel_bridge");
		checkFail([](MfgDirectInput& i) { i.hasOutput = false; }, "no_uav");
		checkFail([](MfgDirectInput& i) { i.outputHasUav = false; }, "no_uav");
		checkFail([](MfgDirectInput& i) { i.outputSampleCount1 = false; }, "no_uav");
		checkFail([](MfgDirectInput& i) { i.outputLayoutUnknown = false; }, "no_uav");
		checkFail([](MfgDirectInput& i) { i.formatMatches = false; }, "fmt_mismatch");
		checkFail([](MfgDirectInput& i) { i.hudUavCompat = false; }, "fmt_mismatch");
		checkFail([](MfgDirectInput& i) { i.sizeMatchesSlot1 = false; }, "size_mismatch");
		checkFail([](MfgDirectInput& i) { i.aliasesOutputReal = true; }, "alias_output_real");
		checkFail([](MfgDirectInput& i) { i.aliasesOtherResource = true; }, "alias_resource");
		checkFail([](MfgDirectInput& i) { i.strictSubrect = true; }, "strict_subrect");

		// MfgCopiesTracker + FormatSummaryJson: direct_first, direct_first_reason, out_ptr_stable
		{
			xefg_mfg_copies::MfgCopiesTracker tr;
			xefg_mfg_copies::WindowSummary sum{};
			xefg_mfg_copies::EvalSample s1{};
			s1.frameIndex = 1u;
			s1.frameCount = 2u;
			s1.hasOutput = true;
			s1.outputHasUav = true;
			s1.outputPtr = 0x1000u;
			s1.didDirectFirst = true;
			s1.directFirstReason = "ok";
			CHECK(!tr.RecordEval(s1, 1000ull, sum));

			xefg_mfg_copies::EvalSample s2{};
			s2.frameIndex = 2u;
			s2.frameCount = 2u;
			s2.hasOutput = true;
			s2.outputHasUav = true;
			s2.outputPtr = 0x1000u; // same pointer across pair -> out_ptr_stable:true
			s2.didGeneratedCopy = true;
			CHECK(tr.RecordEval(s2, 11000ull, sum));
			CHECK(sum.directFirstCount == 1u);
			CHECK(std::strcmp(sum.lastDirectFirstReason, "ok") == 0);
			CHECK(sum.outPtrPairs == 1u && sum.outPtrSameCount == 1u);
			const std::string j1 = xefg_mfg_copies::FormatSummaryJson(sum, "R10G10B10A2_UNORM", "R10G10B10A2_UNORM");
			CHECK(j1.find("\"direct_first\":1") != std::string::npos);
			CHECK(j1.find("\"direct_first_reason\":\"ok\"") != std::string::npos);
			CHECK(j1.find("\"out_ptr_stable\":true") != std::string::npos);

			// Different outputPtr on frameIndex 2 -> out_ptr_stable:false
			xefg_mfg_copies::EvalSample s3 = s1;
			s3.didDirectFirst = false;
			s3.directFirstReason = "env_off";
			CHECK(!tr.RecordEval(s3, 12000ull, sum));
			xefg_mfg_copies::EvalSample s4 = s2;
			s4.outputPtr = 0x2000u;
			CHECK(tr.RecordEval(s4, 22000ull, sum));
			CHECK(sum.directFirstCount == 0u);
			CHECK(sum.outPtrPairs == 1u && sum.outPtrSameCount == 0u);
			const std::string j2 = xefg_mfg_copies::FormatSummaryJson(sum, "R10G10B10A2_UNORM", "none");
			CHECK(j2.find("\"direct_first\":0") != std::string::npos);
			CHECK(j2.find("\"direct_first_reason\":\"env_off\"") != std::string::npos);
			CHECK(j2.find("\"out_ptr_stable\":false") != std::string::npos);
		}
	}

	// ---- Where the generated frames are written from 3x on: when the composition may write the game's picture, and the log of it (MfgOutputsPolicy.h)
	{
		using namespace xefg_mfg_outputs;
		GameOutput ok{};
		ok.frameCount = 2u;
		ok.has = ok.uav = ok.sameFormat = ok.sameSize = true;
		CHECK(std::strcmp(CheckGameOutput(ok), "ok") == 0);
		{
			GameOutput native = ok; // native Vulkan: at 2x as well
			native.frameCount = 1u;
			CHECK(std::strcmp(CheckGameOutput(native), "not_at_2x") == 0);
			native.at2x = true;
			CHECK(std::strcmp(CheckGameOutput(native), "ok") == 0);
		}
		const auto fails = [&](auto change, const char* reason) {
			GameOutput in = ok;
			change(in);
			CHECK(std::strcmp(CheckGameOutput(in), reason) == 0);
		};
		fails([](GameOutput& i) { i.on = false; }, "off_in_menu");
		fails([](GameOutput& i) { i.vulkan = true; }, "vulkan"); // that route stays as it is
		fails([](GameOutput& i) { i.frameCount = 1u; }, "not_at_2x");
		fails([](GameOutput& i) { i.xefgWritesIt = true; }, "xefg_writes_it");
		fails([](GameOutput& i) { i.has = false; }, "no_uav");
		fails([](GameOutput& i) { i.uav = false; }, "no_uav");
		fails([](GameOutput& i) { i.sameFormat = false; }, "other_format");
		fails([](GameOutput& i) { i.sameSize = false; }, "other_size");
		fails([](GameOutput& i) { i.isTheRealOne = true; }, "used_otherwise");
		fails([](GameOutput& i) { i.isAnInput = true; }, "used_otherwise");
		fails([](GameOutput& i) { i.partOnly = true; }, "part_only");

		// 2x says nothing. At 3x the first four sets are in the log, with the pictures by letters
		Log log;
		std::string line;
		for (int i = 0; i < 5; ++i)
			CHECK(!log.Frame(0x100u, 0u, 1u, 1u, How::Copied, line));
		for (uint32_t set = 1u; set <= 6u; ++set)
		{
			CHECK(!log.Frame(0x100u, 0x900u, 1u, 2u, How::Copied, line));
			const bool said = log.Frame(set == 2u ? 0x100u : 0x200u, 0u, 2u, 2u, How::Copied, line);
			CHECK(said == (set <= kSets));
			if (set == 1u)
				CHECK(line == R"(mfg_outputs {"mult":3,"set":1,"whole":true,"frames":"1 A copied (real B), 2 C copied"})");
			if (set == 2u) // the same picture twice
				CHECK(line == R"(mfg_outputs {"mult":3,"set":2,"whole":true,"frames":"1 A copied (real B), 2 A copied"})");
		}
		// After that only one that was written in another way
		CHECK(!log.Frame(0x100u, 0u, 1u, 2u, How::Real, line));
		CHECK(log.Frame(0x200u, 0u, 2u, 2u, How::Left, line) && line == R"(mfg_outputs {"mult":3,"set":7,"whole":true,"frames":"1 A real, 2 C left"})");
		CHECK(!log.Frame(0x100u, 0u, 1u, 2u, How::Real, line) && !log.Frame(0x200u, 0u, 2u, 2u, How::Left, line));
		CHECK(!log.Frame(0x100u, 0u, 1u, 2u, How::Own, line));
		CHECK(log.Frame(0x200u, 0u, 2u, 2u, How::Own, line) && line.find("1 A own, 2 C own") != std::string::npos);
		// Another multiplier: four again, and letters from the start. A set that stops halfway is told when the next one begins
		CHECK(!log.Frame(0x200u, 0u, 1u, 3u, How::Xefg, line) && !log.Frame(0x300u, 0u, 2u, 3u, How::Copied, line));
		CHECK(log.Frame(0x200u, 0u, 1u, 3u, How::Later, line) && line == R"(mfg_outputs {"mult":4,"set":1,"whole":false,"frames":"1 A xefg, 2 B copied"})");
		CHECK(!log.Frame(0u, 0u, 2u, 3u, How::Later, line));
		CHECK(log.Frame(0x400u, 0u, 3u, 3u, How::Later, line) && line == R"(mfg_outputs {"mult":4,"set":2,"whole":true,"frames":"1 A later, 2 none later, 3 C later"})");
		// And not without end, whatever a game does
		uint32_t lines = 0u;
		for (uint32_t i = 0; i < 10000u; ++i)
		{
			const uint32_t count = 2u + i / 10u % 2u;
			for (uint32_t index = 1u; index <= count; ++index)
				lines += log.Frame(0x100u, 0u, index, count, i % 2u ? How::Own : How::Real, line) ? 1u : 0u;
		}
		CHECK(lines > 0u && lines <= kChanges * kSets + kOthers);
		Log steady;
		lines = 0u;
		for (uint32_t i = 0; i < 1000u; ++i)
			for (uint32_t index = 1u; index <= 2u; ++index)
				lines += steady.Frame(0x100u, 0u, index, 2u, i % 2u ? How::Own : How::Real, line) ? 1u : 0u;
		CHECK(lines == kSets + kOthers);

		// The count beside the copies
		xefg_mfg_copies::MfgCopiesTracker copies;
		xefg_mfg_copies::WindowSummary sum{};
		xefg_mfg_copies::EvalSample sample{};
		sample.frameCount = 2u;
		sample.didCompose = true;
		CHECK(!copies.RecordEval(sample, 1000ull, sum));
		sample.frameIndex = 2u;
		CHECK(copies.RecordEval(sample, 11000ull, sum) && sum.composedCount == 2u);
		CHECK(xefg_mfg_copies::FormatSummaryJson(sum, "R10G10B10A2_UNORM", "none").find("\"composed\":2,") != std::string::npos);

		CHECK(xefg_ab::IsKnownMeasureFeature("compose_into_output"));
	}

	// ---- v17r119 (O0): QueueProbePolicy env parsing, window bounds, classifier & JSON ----
	{
		using namespace QueueProbePolicy;

		// Env parsing (default off)
		CHECK(!ParseProbeEnabledEnv(std::string_view("")));
		CHECK(!ParseProbeEnabledEnv(std::string_view("0")));
		CHECK(!ParseProbeEnabledEnv(std::string_view("false")));
		CHECK(!ParseProbeEnabledEnv(std::string_view("off")));
		CHECK(ParseProbeEnabledEnv(std::string_view("1")));
		CHECK(ParseProbeEnabledEnv(std::string_view(" true ")));
		CHECK(ParseProbeEnabledEnv(std::string_view("ON")));
		CHECK(ParseProbeEnabledEnv(std::wstring_view(L"1")));
		CHECK(!ParseProbeEnabledEnv(std::wstring_view(L"0")));

		// Frame count env parsing & max-60 clamp
		CHECK(ParseProbeFramesEnv(std::string_view("")) == kDefaultProbeRealFrames);
		CHECK(ParseProbeFramesEnv(std::string_view("0")) == kDefaultProbeRealFrames);
		CHECK(ParseProbeFramesEnv(std::string_view("-5")) == kDefaultProbeRealFrames);
		CHECK(ParseProbeFramesEnv(std::string_view("abc")) == kDefaultProbeRealFrames);
		CHECK(ParseProbeFramesEnv(std::string_view("1")) == 1u);
		CHECK(ParseProbeFramesEnv(std::string_view("25")) == 25u);
		CHECK(ParseProbeFramesEnv(std::string_view("60")) == 60u);
		CHECK(ParseProbeFramesEnv(std::string_view("120")) == kMaxProbeRealFrames);
		CHECK(ParseProbeFramesEnv(std::wstring_view(L"75")) == kMaxProbeRealFrames);

		// Window warmup (120 real frames) -> capture (10 real frames) -> done
		{
			WindowState ws;
			ws.Configure(10u, 120u, 5000u);
			for (uint32_t i = 0; i < 120u; ++i)
				CHECK(ws.OnRealFrameStart() == WindowState::Transition::None);
			CHECK(!ws.active && !ws.done);
			CHECK(ws.OnRealFrameStart() == WindowState::Transition::Started);
			CHECK(ws.active && ws.capturedFrames == 1u);
			for (uint32_t i = 2u; i <= 10u; ++i)
				CHECK(ws.OnRealFrameStart() == WindowState::Transition::None);
			CHECK(ws.active && ws.capturedFrames == 10u);
			CHECK(ws.OnRealFrameStart() == WindowState::Transition::Finished);
			CHECK(!ws.active && ws.done);
			CHECK(ws.OnRealFrameStart() == WindowState::Transition::None);
		}

		// Line cap enforcement (5000 lines)
		{
			WindowState ws;
			ws.Configure(10u, 0u, 3u);
			CHECK(ws.OnRealFrameStart() == WindowState::Transition::Started);
			bool hitCap = false;
			CHECK(ws.TryConsumeLine(hitCap) && !hitCap);
			CHECK(ws.TryConsumeLine(hitCap) && !hitCap);
			CHECK(ws.TryConsumeLine(hitCap) && hitCap);
			CHECK(ws.done && !ws.active && ws.linesEmitted == 3u);
			CHECK(!ws.TryConsumeLine(hitCap));
		}

		auto makeExec = [](uint64_t q, QueueType qt, uint32_t n, std::initializer_list<uint32_t> fg) {
			ProbeEvent e{};
			e.kind = EventKind::Exec;
			e.queue = q;
			e.queueType = qt;
			e.listCount = n;
			for (uint32_t k : fg)
			{
				if (e.fgIndexCount < e.fgIndices.size())
					e.fgIndices[e.fgIndexCount++] = k;
			}
			return e;
		};
		auto makeFenceEv = [](EventKind k, uint64_t q, QueueType qt, uint64_t f, uint64_t v) {
			ProbeEvent e{};
			e.kind = k;
			e.queue = q;
			e.queueType = qt;
			e.fence = f;
			e.value = v;
			return e;
		};

		constexpr uint64_t kGameQ = 0x1000u;
		constexpr uint64_t kFgQ = 0x2000u;
		constexpr uint64_t kFenceA = 0xA000u;
		constexpr uint64_t kFenceB = 0xB000u;

		// Case 1: A/B serial (game Signal A -> fg Wait A -> fg eval 1..2 -> fg Signal B -> game Wait B)
		{
			std::vector<ProbeEvent> evs;
			for (uint64_t f = 1; f <= 3; ++f)
			{
				evs.push_back(makeExec(kGameQ, QueueType::Direct, 2, {}));
				evs.push_back(makeFenceEv(EventKind::Signal, kGameQ, QueueType::Direct, kFenceA, f));
				evs.push_back(makeFenceEv(EventKind::Wait, kFgQ, QueueType::Compute, kFenceA, f));
				evs.push_back(makeExec(kFgQ, QueueType::Compute, 1, { 1u }));
				evs.push_back(makeExec(kFgQ, QueueType::Compute, 1, { 2u }));
				evs.push_back(makeFenceEv(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, f));
				evs.push_back(makeFenceEv(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, f));
			}
			const Summary s = Classify(evs.data(), evs.size(), 10u, false, false);
			CHECK(s.pattern == Pattern::ABSerial);
			CHECK(s.gameQ == kGameQ && s.fgQ == kFgQ);
			CHECK(s.fenceA == kFenceA && s.fenceB == kFenceB);
			CHECK(s.bAfterLastEval && s.gameWaitsB && !s.sameQueue);
			const std::string js = FormatSummaryJson(s);
			CHECK(js.find("\"pattern\":\"a_b_serial\"") != std::string::npos);
			CHECK(js.find("\"b_after_last_eval\":true") != std::string::npos);
			CHECK(js.find("\"game_waits_b\":true") != std::string::npos);
			CHECK(js.find("\"same_queue\":false") != std::string::npos);
			CHECK(js.find("\"present\":\"n/a\"") != std::string::npos);
			CHECK(js.find("\"host\":true") == std::string::npos);
		}

		// Case 2: Same queue (FG shares queue with game)
		{
			std::vector<ProbeEvent> evs = {
				makeExec(kGameQ, QueueType::Direct, 2, {}),
				makeExec(kGameQ, QueueType::Direct, 1, { 1u }),
				makeExec(kGameQ, QueueType::Direct, 1, { 2u }),
			};
			const Summary s = Classify(evs.data(), evs.size(), 10u, true, true);
			CHECK(s.sameQueue);
			CHECK(s.pattern == Pattern::Other);
			CHECK(s.gameQ == kGameQ && s.fgQ == kGameQ);
			const std::string js = FormatSummaryJson(s);
			CHECK(js.find("\"same_queue\":true") != std::string::npos);
			CHECK(js.find("\"host\":true") != std::string::npos);
			CHECK(js.find("\"present\":\"n/a\"") == std::string::npos);
		}

		// Case 3: No fence handoff observed
		{
			std::vector<ProbeEvent> evs = {
				makeExec(kGameQ, QueueType::Direct, 2, {}),
				makeExec(kFgQ, QueueType::Compute, 1, { 1u }),
				makeExec(kFgQ, QueueType::Compute, 1, { 2u }),
			};
			const Summary s = Classify(evs.data(), evs.size(), 10u, false, false);
			CHECK(!s.sameQueue);
			CHECK(s.pattern == Pattern::Unknown);
			CHECK(s.fenceA == 0u && s.fenceB == 0u);
			CHECK(!s.bAfterLastEval && !s.gameWaitsB);
		}

		// Case 4: B signaled right after eval 1 (before eval 2)
		{
			std::vector<ProbeEvent> evs = {
				makeExec(kGameQ, QueueType::Direct, 2, {}),
				makeFenceEv(EventKind::Signal, kGameQ, QueueType::Direct, kFenceA, 1u),
				makeFenceEv(EventKind::Wait, kFgQ, QueueType::Compute, kFenceA, 1u),
				makeExec(kFgQ, QueueType::Compute, 1, { 1u }),
				makeFenceEv(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, 1u),
				makeFenceEv(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, 1u),
				makeExec(kFgQ, QueueType::Compute, 1, { 2u }),
			};
			const Summary s = Classify(evs.data(), evs.size(), 10u, false, false);
			CHECK(!s.sameQueue);
			CHECK(s.fenceA == kFenceA && s.fenceB == kFenceB);
			CHECK(s.gameWaitsB);
			CHECK(!s.bAfterLastEval);
			CHECK(s.pattern == Pattern::Other);
		}

		// JSON formatting sanity
		{
			ProbeEvent execEv = makeExec(kFgQ, QueueType::Compute, 2, { 1u, 2u });
			execEv.tUs = 420u;
			const std::string jExec = FormatEventJson(execEv);
			CHECK(jExec.find("\"ev\":\"exec\"") != std::string::npos);
			CHECK(jExec.find("\"fg\":[1,2]") != std::string::npos);

			ProbeEvent cpuWait{};
			cpuWait.tUs = 500u;
			cpuWait.kind = EventKind::CpuWait;
			cpuWait.queueType = QueueType::Cpu;
			cpuWait.fence = kFenceB;
			cpuWait.value = 7u;
			cpuWait.completedValue = 6u;
			const std::string jWait = FormatEventJson(cpuWait);
			CHECK(jWait.find("\"ev\":\"cpu_wait\"") != std::string::npos);
			CHECK(jWait.find("\"done\":6") != std::string::npos);

			const std::string jDone = FormatDoneJson(123u);
			CHECK(jDone == "queue_probe {\"state\":\"done\",\"lines\":123}");
		}
	}

	// v17r120 (Step 1): GameReadsDonePolicy — shared invariant for OptiScaler InputsCaptured + future O1 overlap
	{
		using namespace game_reads_done;

		auto makeOk = []() noexcept {
			Inputs in{};
			in.hasContext = true;
			in.hasXefgHandle = true;
			in.interpEnabled = true;
			in.captureOk = true;
			in.hasAllInputs = true;
			in.fp16NoContext = false;
			in.copyMatchesOutput = true;
			in.strictSubrectMismatch = false;
			in.verifyOn = false;
			in.mfgDirectPair = false;
			in.intelBridge = false;
			in.vkWmmaBridge = false;
			in.vkd3d = false;
			return in;
		};

		// All-good case -> done=true, reason="ok"
		{
			const auto d = Decide(makeOk());
			CHECK(d.done);
			CHECK(std::strcmp(d.reason, "ok") == 0);
			const std::string j = FormatDecisionJson(d);
			CHECK(j == "game_reads_done {\"inputs_captured\":1,\"overlap_eligible\":true,\"reason\":\"ok\"}");
		}

		// Individual reason checks
		{ auto in = makeOk(); in.hasContext = false; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "no_context") == 0); }
		{ auto in = makeOk(); in.hasXefgHandle = false; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "no_context") == 0); }
		{ auto in = makeOk(); in.interpEnabled = false; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "interp_off") == 0); }
		{ auto in = makeOk(); in.hasAllInputs = false; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "missing_input") == 0); }
		{ auto in = makeOk(); in.captureOk = false; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "capture_failed") == 0); }
		{ auto in = makeOk(); in.fp16NoContext = true; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "fp16_no_context") == 0); }
		{ auto in = makeOk(); in.copyMatchesOutput = false; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "copy_mismatch") == 0); }
		{ auto in = makeOk(); in.strictSubrectMismatch = true; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "subrect_mismatch") == 0); }
		{ auto in = makeOk(); in.verifyOn = true; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "verify_on") == 0); }
		{ auto in = makeOk(); in.mfgDirectPair = true; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "mfg_direct") == 0); }
		{ auto in = makeOk(); in.intelBridge = true; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "intel_bridge") == 0); }
		{ auto in = makeOk(); in.vkWmmaBridge = true; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "vk_wmma_bridge") == 0); }
		{ auto in = makeOk(); in.vkd3d = true; const auto d = Decide(in); CHECK(!d.done && std::strcmp(d.reason, "vkd3d") == 0); }

		// Priority order checks
		{
			auto in = makeOk();
			in.verifyOn = true;
			in.intelBridge = true;
			const auto d = Decide(in);
			CHECK(!d.done && std::strcmp(d.reason, "verify_on") == 0);
		}
		{
			auto in = makeOk();
			in.hasContext = false;
			in.interpEnabled = false;
			const auto d = Decide(in);
			CHECK(!d.done && std::strcmp(d.reason, "no_context") == 0);
		}
		{
			auto in = makeOk();
			in.captureOk = false;
			in.fp16NoContext = true;
			const auto d = Decide(in);
			CHECK(!d.done && std::strcmp(d.reason, "capture_failed") == 0);
		}
		{
			auto in = makeOk();
			in.mfgDirectPair = true;
			in.vkWmmaBridge = true;
			in.vkd3d = true;
			const auto d = Decide(in);
			CHECK(!d.done && std::strcmp(d.reason, "mfg_direct") == 0);
			const std::string j = FormatDecisionJson(d);
			CHECK(j == "game_reads_done {\"inputs_captured\":0,\"overlap_eligible\":false,\"reason\":\"mfg_direct\"}");
		}

		// ResolveLaterEval: R1/R2/R3 redirection and mid-pair context reset drop
		{
			LaterEvalInput le{};
			le.frameIndex = 1u;
			le.pairDoneSet = true;
			le.pairDoneGen = 5u;
			le.hasContext = true;
			le.contextGen = 5u;
			le.pairValid = true;
			le.hasCapturedBackbuffer = true;
			CHECK(ResolveLaterEval(le) == LaterEvalAction::UseGameBackbuffer);

			le.frameIndex = 2u;
			CHECK(ResolveLaterEval(le) == LaterEvalAction::UseDllCopy);

			le.pairDoneSet = false;
			CHECK(ResolveLaterEval(le) == LaterEvalAction::UseGameBackbuffer);

			le.pairDoneSet = true;
			le.contextGen = 6u; // mid-pair context recreate
			CHECK(ResolveLaterEval(le) == LaterEvalAction::DropLeaveOutput);

			le.contextGen = 5u;
			le.hasContext = false;
			CHECK(ResolveLaterEval(le) == LaterEvalAction::DropLeaveOutput);

			le.hasContext = true;
			le.pairValid = false;
			CHECK(ResolveLaterEval(le) == LaterEvalAction::DropLeaveOutput);

			le.pairValid = true;
			le.hasCapturedBackbuffer = false;
			CHECK(ResolveLaterEval(le) == LaterEvalAction::DropLeaveOutput);
		}

		// 10s SummaryTracker + FormatSummaryJson
		{
			SummaryTracker tr;
			SummaryWindow w{};
			CHECK(!tr.MaybeFlush(1000u, w));
			tr.RecordSet({ true, "ok" });
			tr.RecordSet({ true, "ok" });
			tr.RecordSet({ false, "intel_bridge" });
			tr.RecordRedirectedReal();
			tr.RecordRedirectedReal();
			tr.RecordRedirectedSkip();
			tr.RecordRedirectedBorder();
			tr.RecordSetDropped();
			CHECK(!tr.MaybeFlush(10999u, w));
			CHECK(tr.MaybeFlush(11000u, w));
			CHECK(w.sets == 3u && w.done == 2u);
			CHECK(w.redirectedReal == 2u && w.redirectedSkip == 1u && w.redirectedBorder == 1u && w.setDropped == 1u);
			CHECK(std::strcmp(w.topReason, "ok") == 0);
			const std::string j = FormatSummaryJson(w);
			CHECK(j == "game_reads_done_summary {\"sets\":3,\"done\":2,\"redirected_real\":2,\"redirected_skip\":1,\"redirected_border\":1,\"set_dropped\":1,\"top_reason\":\"ok\"}");
		}

		// mfg_copies JSON includes "game_reads_done"
		{
			xefg_mfg_copies::MfgCopiesTracker mct;
			xefg_mfg_copies::EvalSample s{};
			s.frameIndex = 1u;
			s.frameCount = 2u;
			s.gameReadsDoneReason = "ok";
			xefg_mfg_copies::WindowSummary sum{};
			CHECK(!mct.RecordEval(s, 1000u, sum));
			s.gameReadsDoneReason = "intel_bridge";
			CHECK(mct.RecordEval(s, 12000u, sum));
			const std::string j = xefg_mfg_copies::FormatSummaryJson(sum, "R8G8B8A8_UNORM", "none");
			CHECK(j.find("\"game_reads_done\":\"intel_bridge\"") != std::string::npos);
		}
	}

	// v17r121 (O0b): HostReadsDonePolicy — host-mode resource tag validity classification
	{
		using namespace host_reads_done;

		auto makeOnlyNowAll = []() noexcept {
			TagCounts c{};
			c.Add(ResType::Depth, Validity::OnlyNow);
			c.Add(ResType::MotionVector, Validity::OnlyNow);
			c.Add(ResType::Hudless, Validity::OnlyNow);
			c.Add(ResType::Ui, Validity::OnlyNow);
			return c;
		};

		// fg_off
		{
			const auto d = Decide(makeOnlyNowAll(), false);
			CHECK(!d.eligible && std::strcmp(d.reason, "fg_off") == 0);
		}
		// no_tags
		{
			TagCounts empty{};
			const auto d = Decide(empty, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "no_tags") == 0);
			CHECK(std::strcmp(ValiditySummary(empty, ResType::Depth), "none") == 0);
		}
		// unknown_validity
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::Depth, Validity::Unknown);
			const auto d = Decide(c, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "unknown_validity") == 0);
			CHECK(std::strcmp(ValiditySummary(c, ResType::Depth), "unknown") == 0);
		}
		// until_present_depth (and mixed summary check)
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::Depth, Validity::UntilPresent);
			const auto d = Decide(c, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "until_present_depth") == 0);
			CHECK(std::strcmp(ValiditySummary(c, ResType::Depth), "mixed") == 0);
		}
		// until_present_mv
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::MotionVector, Validity::UntilPresent);
			const auto d = Decide(c, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "until_present_mv") == 0);
		}
		// until_present_hudless
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::Hudless, Validity::UntilPresent);
			const auto d = Decide(c, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "until_present_hudless") == 0);
		}
		// until_present_ui
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::Ui, Validity::UntilPresent);
			const auto d = Decide(c, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "until_present_ui") == 0);
		}
		// until_present_other
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::Other, Validity::UntilPresent);
			const auto d = Decide(c, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "until_present_other") == 0);
		}
		// Priority check: depth + mv until_present -> until_present_depth
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::MotionVector, Validity::UntilPresent);
			c.Add(ResType::Depth, Validity::UntilPresent);
			const auto d = Decide(c, true);
			CHECK(!d.eligible && std::strcmp(d.reason, "until_present_depth") == 0);
		}
		// Backbuffer until_present while all other types are only_now -> eligible=true, reason="ok"
		{
			auto c = makeOnlyNowAll();
			c.Add(ResType::Backbuffer, Validity::UntilPresent);
			const auto d = Decide(c, true);
			CHECK(d.eligible && std::strcmp(d.reason, "ok") == 0);
			CHECK(std::strcmp(ValiditySummary(c, ResType::Backbuffer), "until_present") == 0);
			CHECK(std::strcmp(ValiditySummary(c, ResType::Depth), "only_now") == 0);
			const std::string tv = FormatTagValidityJson(c);
			CHECK(tv == "{\"depth\":\"only_now\",\"mv\":\"only_now\",\"hudless\":\"only_now\",\"ui\":\"only_now\",\"backbuffer\":\"until_present\"}");
			const std::string dj = FormatDecisionJson(d, c.TotalTags());
			CHECK(dj == "host_reads_done {\"eligible\":true,\"reason\":\"ok\",\"tags\":5}");

			// QueueProbePolicy host summary includes tag_validity
			QueueProbePolicy::Summary qs{};
			qs.isHost = true;
			qs.hasPresent = true;
			qs.frames = 10u;
			const std::string qj = QueueProbePolicy::FormatSummaryJson(qs, tv.c_str());
			CHECK(qj.find("\"host\":true") != std::string::npos);
			CHECK(qj.find("\"tag_validity\":{\"depth\":\"only_now\"") != std::string::npos);
		}
	}

	// v17r122c: InitTimingPolicy (first init, recreate, deferred WMMA, QPC clamping)
	{
		using namespace init_timing;
		CHECK(TicksToMs(10000, 10000000) > 0.999 && TicksToMs(10000, 10000000) < 1.001);
		CHECK(TicksToMs(0, 10000000) == 0.0);
		CHECK(TicksToMs(-5, 10000000) == 0.0);
		CHECK(TicksToMs(100, 0) == 0.0);
		CHECK(DeltaMs(100, 250, 1000) > 149.99 && DeltaMs(100, 250, 1000) < 150.01);
		CHECK(DeltaMs(0, 250, 1000) == 0.0);
		CHECK(DeltaMs(300, 250, 1000) == 0.0);

		// First context: plugin_to_ready_ms + all first-init fields + other
		Fields f1{};
		f1.recreate = false;
		f1.totalMs = 1200.0;
		f1.xefgLoadMs = 12.5;
		f1.modelPortMs = 8.25;
		f1.cudaInstallMs = 30.0;
		f1.wmmaInstallMs = 122.0;
		f1.preContextMs = 260.0;
		f1.hudPipelinesMs = 180.0;
		f1.xefgCreateMs = 5.33;
		f1.xefgInitMs = 219.69;
		const double other1 = ComputeOtherMs(f1);
		CHECK(other1 > 362.22 && other1 < 362.24);
		const std::string j1 = FormatInitTimingJson(f1);
		CHECK(j1 == "{\"plugin_to_ready_ms\":1200.00,\"xefg_load\":12.50,\"model_port\":8.25,"
		            "\"cuda_install\":30.00,\"wmma_install\":122.00,\"pre_context\":260.00,"
		            "\"hud_pipelines\":180.00,\"xefg_create\":5.33,\"xefg_init\":219.69,"
		            "\"other\":362.23}");
		CHECK(j1.find("\"recreate\"") == std::string::npos);
		CHECK(j1.find("\"wmma_deferred_ms\"") == std::string::npos);

		// Recreated context: recreate=true, recreate_ms, omits first-init fields
		Fields f2{};
		f2.recreate = true;
		f2.totalMs = 250.0;
		f2.xefgLoadMs = 99.0; // must be ignored on recreate
		f2.cudaInstallMs = 88.0; // must be ignored on recreate
		f2.preContextMs = 2.0;
		f2.hudPipelinesMs = 0.0;
		f2.xefgCreateMs = 5.0;
		f2.xefgInitMs = 220.0;
		const double other2 = ComputeOtherMs(f2);
		CHECK(other2 > 22.99 && other2 < 23.01);
		const std::string j2 = FormatInitTimingJson(f2);
		CHECK(j2 == "{\"recreate\":true,\"recreate_ms\":250.00,\"pre_context\":2.00,"
		            "\"hud_pipelines\":0.00,\"xefg_create\":5.00,\"xefg_init\":220.00,"
		            "\"other\":23.00}");
		CHECK(j2.find("plugin_to_ready_ms") == std::string::npos);
		CHECK(j2.find("xefg_load") == std::string::npos);
		CHECK(j2.find("model_port") == std::string::npos);
		CHECK(j2.find("cuda_install") == std::string::npos);
		CHECK(j2.find("wmma_install") == std::string::npos);

		// Recreated context with deferred WMMA cost
		Fields f3 = f2;
		f3.totalMs = 370.0;
		f3.hasWmmaDeferred = true;
		f3.wmmaDeferredMs = 120.5;
		const std::string j3 = FormatInitTimingJson(f3);
		CHECK(j3.find("\"wmma_deferred_ms\":120.50") != std::string::npos);
		CHECK(j3.find("\"other\":22.50") != std::string::npos);

		// Sum exceeding total clamps other to 0.00
		Fields f4{};
		f4.recreate = true;
		f4.totalMs = 10.0;
		f4.xefgInitMs = 50.0;
		CHECK(ComputeOtherMs(f4) == 0.0);
		CHECK(FormatInitTimingJson(f4).find("\"other\":0.00") != std::string::npos);
	}

	// v17r122a: HudShaderCache (FNV-64 Python/C++ parity, CRLF invariance, hit/mismatch/missing)
	{
		using namespace hud_shaders;
		constexpr char kSrcLf[] = "// test\nvoid main() {}\n";
		constexpr char kSrcCrlf[] = "// test\r\nvoid main() {}\r\n";
		const uint64_t hLf = ComputeShaderKeyHash(kSrcLf, sizeof(kSrcLf) - 1, "main", "cs_5_0", 0x8000u);
		const uint64_t hCrlf = ComputeShaderKeyHash(kSrcCrlf, sizeof(kSrcCrlf) - 1, "main", "cs_5_0", 0x8000u);
		CHECK(hLf == 0xD9A64FB5A28D3F85ull);
		CHECK(hLf == hCrlf);
		CHECK(hLf != ComputeShaderKeyHash(kSrcLf, sizeof(kSrcLf) - 1, "main", "cs_5_1", 0x8000u));
		CHECK(hLf != ComputeShaderKeyHash(kSrcLf, sizeof(kSrcLf) - 1, "main", "cs_5_0", 0u));

		static constexpr uint8_t kFakeDxbc[4] = { 'D', 'X', 'B', 'C' };
		const PrecompiledShaderEntry tbl[1] = {
			{ "main", "cs_5_0", 0x8000u, hLf, kFakeDxbc, sizeof(kFakeDxbc) },
		};
		const auto hit = FindPrecompiledInTable(tbl, 1, kSrcCrlf, sizeof(kSrcCrlf) - 1, "main", "cs_5_0", 0x8000u);
		CHECK(hit.bytes == kFakeDxbc && hit.size == sizeof(kFakeDxbc) && hit.missReason == nullptr);

		constexpr char kModified[] = "// changed\nvoid main() {}\n";
		const auto mismatch = FindPrecompiledInTable(tbl, 1, kModified, sizeof(kModified) - 1, "main", "cs_5_0", 0x8000u);
		CHECK(mismatch.bytes == nullptr && mismatch.size == 0 && std::strcmp(mismatch.missReason, "src_mismatch") == 0);

		const auto missTarget = FindPrecompiledInTable(tbl, 1, kSrcLf, sizeof(kSrcLf) - 1, "main", "cs_5_1", 0x8000u);
		CHECK(missTarget.bytes == nullptr && std::strcmp(missTarget.missReason, "missing") == 0);

		const auto missFlags = FindPrecompiledInTable(tbl, 1, kSrcLf, sizeof(kSrcLf) - 1, "main", "cs_5_0", 0u);
		CHECK(missFlags.bytes == nullptr && std::strcmp(missFlags.missReason, "missing") == 0);
	}

	// v17r122b: Defer NVIDIA SM 6.10 LinAlg K32 when CUDA is active + idempotent deferred state machine
	{
		using namespace VulkanPolicy;
		// Pure deferral policy: NVIDIA + cudaOk + no env/UI WMMA force -> defer
		CHECK(ShouldDeferNvidiaLinAlg(0x10DEu, /*cudaOk=*/true, /*envForceWmma=*/false, /*uiMode=*/-1));
		CHECK(ShouldDeferNvidiaLinAlg(0x10DEu, /*cudaOk=*/true, /*envForceWmma=*/false, /*uiMode=*/0));
		// XEFG_TENSOR_CORES=0 or CUDA install failure -> cudaOk=false -> must NOT defer
		CHECK(!ShouldDeferNvidiaLinAlg(0x10DEu, /*cudaOk=*/false, /*envForceWmma=*/false, /*uiMode=*/-1));
		// Env or UI explicitly requests WMMA -> must NOT defer
		CHECK(!ShouldDeferNvidiaLinAlg(0x10DEu, /*cudaOk=*/true, /*envForceWmma=*/true, /*uiMode=*/-1));
		CHECK(!ShouldDeferNvidiaLinAlg(0x10DEu, /*cudaOk=*/true, /*envForceWmma=*/false, /*uiMode=*/1));
		// Non-NVIDIA vendors (AMD RDNA 2/3/4, Intel, unknown) -> never defer
		CHECK(!ShouldDeferNvidiaLinAlg(0x1002u, /*cudaOk=*/true, /*envForceWmma=*/false, /*uiMode=*/-1));
		CHECK(!ShouldDeferNvidiaLinAlg(0x8086u, /*cudaOk=*/true, /*envForceWmma=*/false, /*uiMode=*/-1));
		CHECK(!ShouldDeferNvidiaLinAlg(0x0000u, /*cudaOk=*/true, /*envForceWmma=*/false, /*uiMode=*/-1));

		// Deferred state machine: success, idempotent second call, and CUDA <-> WMMA toggles after ready
		NvidiaLinAlgDeferredMachine sm{};
		CHECK(sm.state == NvidiaLinAlgDeferredState::NotStarted && sm.runCount == 0u);
		uint32_t calls = 0u;
		const auto r1 = sm.Ensure([&]() noexcept { ++calls; return true; });
		CHECK(r1.ready && r1.ranNow && r1.state == NvidiaLinAlgDeferredState::Ready && calls == 1u && sm.runCount == 1u);
		const auto r2 = sm.Ensure([&]() noexcept { ++calls; return false; });
		CHECK(r2.ready && !r2.ranNow && r2.state == NvidiaLinAlgDeferredState::Ready && calls == 1u && sm.runCount == 1u);
		// Simulate switching CUDA -> WMMA -> CUDA -> WMMA after ready: cached result, zero re-runs
		for (int toggle = 0; toggle < 4; ++toggle)
		{
			const auto rt = sm.Ensure([&]() noexcept { ++calls; return false; });
			CHECK(rt.ready && !rt.ranNow && rt.state == NvidiaLinAlgDeferredState::Ready && calls == 1u);
		}

		// Failure path: sticky Failed state, subsequent calls do not re-run
		NvidiaLinAlgDeferredMachine smFail{};
		uint32_t failCalls = 0u;
		const auto f1 = smFail.Ensure([&]() noexcept { ++failCalls; return false; });
		CHECK(!f1.ready && f1.ranNow && f1.state == NvidiaLinAlgDeferredState::Failed && failCalls == 1u && smFail.runCount == 1u);
		const auto f2 = smFail.Ensure([&]() noexcept { ++failCalls; return true; });
		CHECK(!f2.ready && !f2.ranNow && f2.state == NvidiaLinAlgDeferredState::Failed && failCalls == 1u && smFail.runCount == 1u);

		// Eager init (Reset to Ready): Ensure returns ready immediately without running
		NvidiaLinAlgDeferredMachine smEager{};
		smEager.Reset(NvidiaLinAlgDeferredState::Ready);
		uint32_t eagerCalls = 0u;
		const auto e1 = smEager.Ensure([&]() noexcept { ++eagerCalls; return false; });
		CHECK(e1.ready && !e1.ranNow && e1.state == NvidiaLinAlgDeferredState::Ready && eagerCalls == 0u);
	}

	// v17r123: DlssgIdlePolicy (checkpoints 60s/180s, dedup, feature/host suppression, exit log, JSON format)
	{
		using namespace dlssg_idle;
		static_assert(std::size(kCheckpointsS) == 2 && kCheckpointsS[0] == 60u && kCheckpointsS[1] == 180u);

		// Before Init: never due and never logs at exit
		State s{};
		CHECK(DueCheckpoint(s, 0u) == 0u);
		CHECK(DueCheckpoint(s, 500000u) == 0u);
		CHECK(!ShouldLogAtExit(s));

		// After Init at t=1000ms: 59s -> 0, 60s -> 60, repeated call -> 0, 179s -> 0, 180s -> 180, repeated -> 0
		s.initSeen = true;
		s.initMs = 1000u;
		CHECK(DueCheckpoint(s, 1000u + 59000u) == 0u);
		CHECK(DueCheckpoint(s, 1000u + 59999u) == 0u);
		CHECK(DueCheckpoint(s, 1000u + 60000u) == 60u);
		CHECK(ClaimDueCheckpoint(s, 1000u + 60000u) == 60u);
		CHECK(DueCheckpoint(s, 1000u + 60000u) == 0u);
		CHECK(ClaimDueCheckpoint(s, 1000u + 179999u) == 0u);
		CHECK(DueCheckpoint(s, 1000u + 180000u) == 180u);
		CHECK(ClaimDueCheckpoint(s, 1000u + 180000u) == 180u);
		CHECK(DueCheckpoint(s, 1000u + 300000u) == 0u);
		CHECK(AllCheckpointsLogged(s));

		// featureCreated or hostActive suppresses both timer checkpoints and exit log
		State sFeat{};
		sFeat.initSeen = true;
		sFeat.initMs = 1000u;
		sFeat.featureCreated = true;
		CHECK(DueCheckpoint(sFeat, 1000u + 60000u) == 0u);
		CHECK(DueCheckpoint(sFeat, 1000u + 180000u) == 0u);
		CHECK(!ShouldLogAtExit(sFeat));

		State sHost{};
		sHost.initSeen = true;
		sHost.initMs = 1000u;
		sHost.hostActive = true;
		CHECK(DueCheckpoint(sHost, 1000u + 60000u) == 0u);
		CHECK(DueCheckpoint(sHost, 1000u + 180000u) == 0u);
		CHECK(!ShouldLogAtExit(sHost));

		// Exit before 60s logs once
		State sShort{};
		sShort.initSeen = true;
		sShort.initMs = 1000u;
		CHECK(DueCheckpoint(sShort, 1000u + 25000u) == 0u);
		CHECK(ShouldLogAtExit(sShort));
		CHECK(ElapsedSeconds(sShort, 1000u + 25000u) == 25u);
		sShort.exitLogged = true;
		CHECK(!ShouldLogAtExit(sShort));

		// Exact JSON formatting for timer and exit
		const std::string jTimer = FormatJson(60u, "timer");
		CHECK(jTimer == "{\"since_init_s\":60,\"at\":\"timer\",\"feature_created\":false,"
			"\"hint\":\"no DLSS-G feature created yet; if FG is on in game, "
			"Streamline never called the mod (check the NVIDIA DLSS override / SL_DLSS_OVERRIDE and sl.dlss_g hooks)\"}");
		const std::string jExit = FormatJson(25u, "exit");
		CHECK(jExit.find("\"since_init_s\":25,\"at\":\"exit\",\"feature_created\":false") != std::string::npos);
	}

	// v17r124a: LogDirPolicy (ChooseLogDir, fallback trigger errors, long-path prefix, JSON escaping, OptiLogMirror log_dir)
	{
		// The log of the session before stays beside the new one, but for one of a start without a game's frames
		{
			namespace fs = std::filesystem;
			const fs::path dir = fs::temp_directory_path() / "xefg_policy_test_log", log = dir / "mod.log", before = dir / "mod.previous.log";
			fs::remove_all(dir);
			fs::create_directories(dir);
			const auto write = [&](size_t bytes, char of) { std::ofstream(log, std::ios::trunc) << std::string(bytes, of); };
			const auto first = [](const fs::path& of) { return std::ifstream(of).get(); };
			log_dir::StartLog(log);
			CHECK(fs::exists(log) && fs::file_size(log) == 0u && !fs::exists(before));
			write(20000u, 'a');
			log_dir::StartLog(log);
			CHECK(fs::file_size(log) == 0u && fs::exists(before) && fs::file_size(before) == 20000u && first(before) == 'a');
			write(2000u, 'b');
			log_dir::StartLog(log);
			CHECK(fs::file_size(log) == 0u && first(before) == 'a');
			write(30000u, 'c');
			log_dir::StartLog(log);
			CHECK(fs::file_size(before) == 30000u && first(before) == 'c');
			fs::remove_all(dir);
		}

		using namespace log_dir;
		CHECK(ChooseLogDir(/*primaryWritable=*/true, /*localAppDataOk=*/false) == Choice::Primary);
		CHECK(ChooseLogDir(/*primaryWritable=*/true, /*localAppDataOk=*/true) == Choice::Primary);
		CHECK(ChooseLogDir(/*primaryWritable=*/false, /*localAppDataOk=*/true) == Choice::Fallback);
		CHECK(ChooseLogDir(/*primaryWritable=*/false, /*localAppDataOk=*/false) == Choice::Off);

		// ERROR_PATH_NOT_FOUND (3), ERROR_ACCESS_DENIED (5), ERROR_WRITE_PROTECT (19)
		CHECK(IsFallbackTriggerError(3u));
		CHECK(IsFallbackTriggerError(5u));
		CHECK(IsFallbackTriggerError(19u));
		CHECK(!IsFallbackTriggerError(0u));
		CHECK(!IsFallbackTriggerError(32u));

		// Long-path prefix for >= MAX_PATH (260)
		const std::wstring shortPath = L"C:\\Games\\foo.log";
		CHECK(ApplyLongPathPrefix(shortPath) == shortPath);
		const std::wstring longPath = L"C:\\" + std::wstring(260u, L'a') + L"\\foo.log";
		CHECK(ApplyLongPathPrefix(longPath) == L"\\\\?\\" + longPath);
		CHECK(ApplyLongPathPrefix(L"\\\\?\\" + longPath) == L"\\\\?\\" + longPath);
		const std::wstring longUnc = L"\\\\server\\share\\" + std::wstring(260u, L'b');
		CHECK(ApplyLongPathPrefix(longUnc) == L"\\\\?\\UNC\\server\\share\\" + std::wstring(260u, L'b'));

		// Exe stem sanitization & JSON formatting
		CHECK(SanitizeExeStem(L"RDR2") == L"RDR2");
		CHECK(SanitizeExeStem(L"game:bad/name.") == L"game_bad_name");
		CHECK(SanitizeExeStem(L"") == L"unknown");
		CHECK(FormatLogDirJson(false, "C:\\Game\\dlssg.log") ==
			"{\"fallback\":false,\"path\":\"C:\\\\Game\\\\dlssg.log\"}");
		CHECK(FormatLogDirJson(true, "C:\\Users\\u\\AppData\\Local\\dlssg-to-xefg\\RDR2\\dlssg.log") ==
			"{\"fallback\":true,\"path\":\"C:\\\\Users\\\\u\\\\AppData\\\\Local\\\\dlssg-to-xefg\\\\RDR2\\\\dlssg.log\"}");
		CHECK(OptiLogMirror::ShouldMirror("info", "log_dir {\"fallback\":true,\"path\":\"x\"}"));
	}

	// v17r124b: BridgeFaultTestPolicy (env parsing, 0..5000 ms clamp, default at=600, kind matching, one-shot triggers)
	{
		using namespace bridge_fault_test;
		// Defaults when all env vars empty -> disabled
		const Config def = ParseConfig("", "", "", "");
		CHECK(def.stallMs == 0u && def.stallKind == Kind::None && def.stallAt == 600u && def.closeFailAt == 0u);
		CHECK(!IsStallEnabled(def, Kind::Intel) && !IsStallEnabled(def, Kind::Wmma));
		CHECK(!ShouldTriggerStall(def, Kind::Intel, 600u, false));
		CHECK(!ShouldTriggerCloseFail(def, 1u, false));

		// Stall ms clamping 0..5000 and invalid inputs
		CHECK(ParseStallMs("0") == 0u);
		CHECK(ParseStallMs(" 750 ") == 750u);
		CHECK(ParseStallMs("5000") == 5000u);
		CHECK(ParseStallMs("99999") == 5000u);
		CHECK(ParseStallMs("-100") == 0u);
		CHECK(ParseStallMs("abc") == 0u);

		// Kind parsing (case-insensitive)
		CHECK(ParseStallKind("intel") == Kind::Intel);
		CHECK(ParseStallKind("INTEL") == Kind::Intel);
		CHECK(ParseStallKind(" wmMa ") == Kind::Wmma);
		CHECK(ParseStallKind("cuda") == Kind::None);

		// Positive index parsing & default at=600
		CHECK(ParsePositiveIndex("", kDefaultStallAt) == 600u);
		CHECK(ParsePositiveIndex("0", kDefaultStallAt) == 600u);
		CHECK(ParsePositiveIndex("abc", kDefaultStallAt) == 600u);
		CHECK(ParsePositiveIndex("120", kDefaultStallAt) == 120u);

		// Active config: fires only on matching kind, exact jobIndex, and once
		const Config c = ParseConfig("800", "wmma", "150", "42");
		CHECK(c.stallMs == 800u && c.stallKind == Kind::Wmma && c.stallAt == 150u && c.closeFailAt == 42u);
		CHECK(!IsStallEnabled(c, Kind::Intel) && IsStallEnabled(c, Kind::Wmma));
		CHECK(!ShouldTriggerStall(c, Kind::Wmma, 149u, false));
		CHECK(ShouldTriggerStall(c, Kind::Wmma, 150u, false));
		CHECK(!ShouldTriggerStall(c, Kind::Wmma, 150u, true));
		CHECK(!ShouldTriggerStall(c, Kind::Intel, 150u, false));
		CHECK(!ShouldTriggerCloseFail(c, 41u, false));
		CHECK(ShouldTriggerCloseFail(c, 42u, false));
		CHECK(!ShouldTriggerCloseFail(c, 42u, true));
		CHECK(FormatTestStallJson(Kind::Wmma, 800u, 150u) == "{\"kind\":\"wmma\",\"ms\":800,\"at\":150}");
	}

	// v17r128: QueueProbe native-only install (unwrap first, zero CreateCommandQueue on wrapped) + StallWatchdog queue_probe_install
	{
		struct MockDevice
		{
			int createQueueCalls = 0;
			MockDevice* unwrapped = nullptr;
			void CreateCommandQueue() noexcept { ++createQueueCalls; }
		};

		// Wrapped device -> unwrap first, log installing:native, create queues ONLY on native device (0 on wrapped)
		{
			MockDevice nativeDev{};
			MockDevice wrappedDev{ 0, &nativeDev };
			std::vector<std::string> order;
			std::string installLog;
			const bool ok = QueueProbePolicy::RunProbeDeviceInstall(
				&wrappedDev,
				[&](MockDevice* in) noexcept -> MockDevice* {
					order.push_back("unwrap");
					return in ? in->unwrapped : nullptr;
				},
				[&](bool unwrappedNative) {
					order.push_back(unwrappedNative ? "installing:native" : "installing:wrapped");
					installLog = QueueProbePolicy::FormatInstallingJson(unwrappedNative);
				},
				[&](MockDevice* target) noexcept -> bool {
					order.push_back(target == &nativeDev ? "patch:native" : "patch:wrapped");
					for (int i = 0; i < 3; ++i)
						target->CreateCommandQueue();
					return true;
				});
			CHECK(ok);
			CHECK(wrappedDev.createQueueCalls == 0);
			CHECK(nativeDev.createQueueCalls == 3);
			CHECK(installLog == "queue_probe {\"state\":\"installing\",\"device\":\"native\"}");
			CHECK(order.size() == 3u && order[0] == "unwrap" && order[1] == "installing:native" && order[2] == "patch:native");
		}

		// Un-unwrappable / already-native device -> falls back to input device with installing:wrapped
		{
			MockDevice rawDev{ 0, nullptr };
			std::string installLog;
			const bool ok = QueueProbePolicy::RunProbeDeviceInstall(
				&rawDev,
				[](MockDevice* in) noexcept -> MockDevice* { return in ? in->unwrapped : nullptr; },
				[&](bool unwrappedNative) { installLog = QueueProbePolicy::FormatInstallingJson(unwrappedNative); },
				[](MockDevice* target) noexcept -> bool {
					for (int i = 0; i < 3; ++i)
						target->CreateCommandQueue();
					return true;
				});
			CHECK(ok);
			CHECK(rawDev.createQueueCalls == 3);
			CHECK(installLog == "queue_probe {\"state\":\"installing\",\"device\":\"wrapped\"}");
		}

		// Null device -> no-op, zero callbacks
		{
			int callbacks = 0;
			MockDevice* nullDev = nullptr;
			const bool ok = QueueProbePolicy::RunProbeDeviceInstall(
				nullDev,
				[&](MockDevice*) noexcept -> MockDevice* { ++callbacks; return nullptr; },
				[&](bool) noexcept { ++callbacks; },
				[&](MockDevice*) noexcept -> bool { ++callbacks; return true; });
			CHECK(!ok && callbacks == 0);
		}

		// StallWatchdog queue_probe_install site fires at >= 1000 ms
		{
			using namespace StallWatchdog;
			StallSnapshot s{};
			s.activeStage = Stage::QueueProbeInstall;
			s.stageEnterMs = 2000u;
			s.nowMs = 2999u;
			CHECK(!EvaluateStall(s).shouldLog);
			s.nowMs = 3000u;
			const auto d = EvaluateStall(s);
			CHECK(d.shouldLog && std::string(d.stage) == "queue_probe_install" && d.elapsedMs == 1000u);
			s.alreadyLoggedThisStall = true;
			CHECK(!EvaluateStall(s).shouldLog);
		}
	}

	// v17r129: QueueProbe a_b_per_eval_serial classifier + per-eval fence telemetry
	{
		using namespace QueueProbePolicy;
		constexpr uint64_t kGameQ = 0x7f370f0ull;
		constexpr uint64_t kFgQ = 0x7f37d20ull;
		constexpr uint64_t kFenceA = 0x53deac50ull;
		constexpr uint64_t kFenceB = 0x53deaa30ull;

		auto mkExec = [](uint64_t q, QueueType qt, uint32_t n, std::initializer_list<uint32_t> fgs) {
			ProbeEvent e{};
			e.kind = EventKind::Exec;
			e.queue = q;
			e.queueType = qt;
			e.listCount = n;
			for (uint32_t idx : fgs)
				if (e.fgIndexCount < e.fgIndices.size())
					e.fgIndices[e.fgIndexCount++] = idx;
			return e;
		};
		auto mkFence = [](EventKind k, uint64_t q, QueueType qt, uint64_t f, uint64_t v) {
			ProbeEvent e{};
			e.kind = k;
			e.queue = q;
			e.queueType = qt;
			e.fence = f;
			e.value = v;
			return e;
		};

		// Case 1: 10 x3-MFG bursts with per-eval exec -> signal B -> game wait B + cpu_wait B (Crimson Desert DLSS-G)
		{
			std::vector<ProbeEvent> evs;
			uint64_t bVal = 100u;
			for (uint64_t f = 1u; f <= 10u; ++f)
			{
				evs.push_back(mkExec(kGameQ, QueueType::Direct, 2u, {}));
				evs.push_back(mkFence(EventKind::Signal, kGameQ, QueueType::Direct, kFenceA, f));
				evs.push_back(mkFence(EventKind::Wait, kFgQ, QueueType::Compute, kFenceA, f));
				for (uint32_t idx = 1u; idx <= 2u; ++idx)
				{
					const uint64_t v = ++bVal;
					evs.push_back(mkExec(kFgQ, QueueType::Compute, 1u, { idx }));
					evs.push_back(mkFence(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, v));
					evs.push_back(mkFence(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, v));
					evs.push_back(mkFence(EventKind::CpuWait, 0u, QueueType::Cpu, kFenceB, v));
				}
			}
			const Summary s = Classify(evs.data(), evs.size(), 10u, false, false);
			CHECK(s.pattern == Pattern::ABPerEvalSerial);
			CHECK(!s.bAfterLastEval && s.bPerEval && s.gameWaitsB && !s.sameQueue);
			CHECK(s.fgEvalExecs == 20u && s.bSignalsPerEval == 20u &&
			      s.bGameWaitsPerEval == 20u && s.bCpuWaitsPerEval == 20u);
			const std::string js = FormatSummaryJson(s);
			CHECK(js.find("\"pattern\":\"a_b_per_eval_serial\"") != std::string::npos);
			CHECK(js.find("\"b_after_last_eval\":false") != std::string::npos);
			CHECK(js.find("\"b_per_eval\":true") != std::string::npos);
			CHECK(js.find("\"eval_sync\":{\"execs\":20,\"sig_b\":20,\"wait_b\":20,\"cpu_wait_b\":20}") != std::string::npos);
		}

		// Case 2: Per-eval GPU wait without cpu_wait -> still a_b_per_eval_serial with cpu_wait_b=0
		{
			std::vector<ProbeEvent> evs;
			uint64_t bVal = 50u;
			for (uint64_t f = 1u; f <= 3u; ++f)
			{
				evs.push_back(mkFence(EventKind::Signal, kGameQ, QueueType::Direct, kFenceA, f));
				evs.push_back(mkFence(EventKind::Wait, kFgQ, QueueType::Compute, kFenceA, f));
				for (uint32_t idx = 1u; idx <= 2u; ++idx)
				{
					const uint64_t v = ++bVal;
					evs.push_back(mkExec(kFgQ, QueueType::Compute, 1u, { idx }));
					evs.push_back(mkFence(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, v));
					evs.push_back(mkFence(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, v));
				}
			}
			const Summary s = Classify(evs.data(), evs.size(), 3u, false, false);
			CHECK(s.pattern == Pattern::ABPerEvalSerial);
			CHECK(s.bPerEval && !s.bAfterLastEval);
			CHECK(s.fgEvalExecs == 6u && s.bSignalsPerEval == 6u &&
			      s.bGameWaitsPerEval == 6u && s.bCpuWaitsPerEval == 0u);

			// A matching wait after exec 2 cannot serialize exec 1.
			std::swap(evs[4], evs[5]);
			const Summary late = Classify(evs.data(), evs.size(), 3u, false, false);
			CHECK(late.pattern == Pattern::Other && !late.bPerEval);
			CHECK(late.bGameWaitsPerEval == 5u);

			// A wait from the next burst must not repair the preceding one.
			std::swap(evs[4], evs[5]);
			std::swap(evs[7], evs[9]);
			const Summary crossed = Classify(evs.data(), evs.size(), 3u, false, false);
			CHECK(crossed.pattern == Pattern::Other && crossed.bGameWaitsPerEval == 5u);
		}

		// Case 3: Single-eval burst (2x FG) -> stays a_b_serial (not a_b_per_eval_serial)
		{
			std::vector<ProbeEvent> evs;
			for (uint64_t f = 1u; f <= 4u; ++f)
			{
				evs.push_back(mkFence(EventKind::Signal, kGameQ, QueueType::Direct, kFenceA, f));
				evs.push_back(mkFence(EventKind::Wait, kFgQ, QueueType::Compute, kFenceA, f));
				evs.push_back(mkExec(kFgQ, QueueType::Compute, 1u, { 1u }));
				evs.push_back(mkFence(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, f));
				evs.push_back(mkFence(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, f));
			}
			const Summary s = Classify(evs.data(), evs.size(), 4u, false, false);
			CHECK(s.pattern == Pattern::ABSerial);
			CHECK(s.bAfterLastEval && !s.bPerEval);
			CHECK(s.fgEvalExecs == 4u && s.bSignalsPerEval == 4u && s.bGameWaitsPerEval == 4u);
		}

		// Case 4: Mismatched fence_b value on eval 2 wait -> does NOT misclassify as a_b_per_eval_serial
		{
			std::vector<ProbeEvent> evs = {
				mkFence(EventKind::Signal, kGameQ, QueueType::Direct, kFenceA, 1u),
				mkFence(EventKind::Wait, kFgQ, QueueType::Compute, kFenceA, 1u),
				mkExec(kFgQ, QueueType::Compute, 1u, { 1u }),
				mkFence(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, 10u),
				mkFence(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, 10u),
				mkExec(kFgQ, QueueType::Compute, 1u, { 2u }),
				mkFence(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, 11u),
				mkFence(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, 99u),
			};
			const Summary s = Classify(evs.data(), evs.size(), 1u, false, false);
			CHECK(s.pattern == Pattern::Other);
			CHECK(!s.bPerEval && !s.bAfterLastEval);
			CHECK(s.fgEvalExecs == 2u && s.bSignalsPerEval == 2u && s.bGameWaitsPerEval == 1u);
		}
	}


	// ---- O1a Queue Overlap policy (OverlapPolicy.h) ----
	{
		using namespace OverlapPolicy;
		using namespace QueueProbePolicy;

		// 1. ParseOverlapEnv
		CHECK(ParseOverlapEnv("1") == 1 && ParseOverlapEnv("true") == 1 && ParseOverlapEnv("ON") == 1);
		CHECK(ParseOverlapEnv("0") == 0 && ParseOverlapEnv("false") == 0 && ParseOverlapEnv("off") == 0);
		CHECK(ParseOverlapEnv("") == -1 && ParseOverlapEnv("maybe") == -1);
		CHECK(ParseOverlapEnv(L"1") == 1 && ParseOverlapEnv(L"0") == 0 && ParseOverlapEnv(L"") == -1);

		// 2. ReleaseAfterEval table (2x..6x + >6x cap at max 3 overlapped gen frames)
		CHECK(ReleaseAfterEval(0u) == 0u);
		CHECK(ReleaseAfterEval(1u) == 0u); // 2x: no early release
		CHECK(ReleaseAfterEval(2u) == 1u); // 3x: K=1, 1 overlapped
		CHECK(ReleaseAfterEval(3u) == 1u); // 4x: K=1, 2 overlapped
		CHECK(ReleaseAfterEval(4u) == 1u); // 5x: K=1, 3 overlapped
		CHECK(ReleaseAfterEval(5u) == 2u); // 6x: K=2, 3 overlapped
		CHECK(ReleaseAfterEval(6u) == 3u); // 7x: K=3, 3 overlapped
		for (uint32_t fc = 2u; fc <= 10u; ++fc)
		{
			const uint32_t k = ReleaseAfterEval(fc);
			CHECK(k >= 1u && (fc - k) <= kMaxOverlappedGenFrames);
		}

		// Helper to build a valid 3x ABSerial event stream matching all 7 O1a conditions
		constexpr uint64_t kGameQ = 0x1001ull;
		constexpr uint64_t kFgQ = 0x2002ull;
		constexpr uint64_t kOtherQ = 0x3003ull;
		constexpr uint64_t kFenceA = 0xAAAAull;
		constexpr uint64_t kFenceB = 0xBBBBull;

		auto mkEv = [](EventKind k, uint64_t q, QueueType qt, uint64_t f, uint64_t v) {
			ProbeEvent e{};
			e.kind = k; e.queue = q; e.queueType = qt; e.fence = f; e.value = v;
			return e;
		};
		auto mkEx = [](uint64_t q, QueueType qt, uint32_t idx) {
			ProbeEvent e{};
			e.kind = EventKind::Exec; e.queue = q; e.queueType = qt;
			e.fgIndexCount = 1u; e.fgIndices[0] = idx;
			return e;
		};
		auto makeValidStream = [&](uint32_t frames, uint32_t evalsPerFrame) {
			std::vector<ProbeEvent> evs;
			for (uint64_t f = 1u; f <= frames; ++f)
			{
				evs.push_back(mkEv(EventKind::Signal, kGameQ, QueueType::Direct, kFenceA, f));
				evs.push_back(mkEv(EventKind::Wait, kFgQ, QueueType::Compute, kFenceA, f));
				for (uint32_t e = 1u; e <= evalsPerFrame; ++e)
					evs.push_back(mkEx(kFgQ, QueueType::Compute, e));
				evs.push_back(mkEv(EventKind::Signal, kFgQ, QueueType::Compute, kFenceB, f));
				evs.push_back(mkEv(EventKind::Wait, kGameQ, QueueType::Direct, kFenceB, f));
			}
			return evs;
		};

		// 3. DecideArm: all 7 conditions pass
		{
			const auto evs = makeValidStream(5u, 2u);
			const Summary sum = Classify(evs.data(), evs.size(), 5u, true, true);
			const ArmDecision dec = DecideArm(sum, evs.data(), evs.size(), false);
			CHECK(dec.shouldArm && std::strcmp(dec.reason, "ok") == 0 && dec.k == 1u);
		}
		// 3aa. XeFG as OptiScaler hosts it, from a log of Dec 23 (RTX 3050, host route): the frames are generated on the queue the game
		// renders on, and the queue that waits for them is XeFG's own, which presents. With the host's word for it that is the reason;
		// without it the values already give it away, since that queue signals A after its wait for B and not before
		{
			std::vector<ProbeEvent> evs;
			const uint64_t kRender = 0x1fc7348aeb0ull, kPresents = 0x1fe004b07f0ull;
			for (uint64_t f = 0u; f < 10u; ++f)
			{
				for (uint32_t e = 1u; e <= 3u; ++e)
				{
					ProbeEvent start{};
					start.kind = EventKind::EvalStart; start.evalIndex = e; start.evalCount = 3u;
					evs.push_back(start);
					evs.push_back(mkEx(kRender, QueueType::Direct, e));
				}
				evs.push_back(mkEv(EventKind::Signal, kRender, QueueType::Direct, kFenceB, 270u + f));
				evs.push_back(mkEv(EventKind::Wait, kPresents, QueueType::Direct, kFenceB, 270u + f));
				evs.push_back(mkEv(EventKind::Signal, kPresents, QueueType::Direct, kFenceA, 270u + f));
				evs.push_back(mkEv(EventKind::Wait, kRender, QueueType::Direct, kFenceA, 270u + f));
			}
			Summary sum = Classify(evs.data(), evs.size(), 10u, true, true);
			CHECK(sum.fgQ == kRender && sum.gameQ == kPresents && !sum.FgOnGameQueue());
			CHECK(!DecideArm(sum, evs.data(), evs.size(), false).shouldArm);
			CHECK(FormatSummaryJson(sum).find("known_game_q") == std::string::npos);
			sum.knownGameQ = kRender;
			CHECK(!DecideArm(sum, evs.data(), evs.size(), false).shouldArm);
			CHECK(std::strcmp(DecideArm(sum, evs.data(), evs.size(), false).reason, "fg_on_game_queue") == 0);
			CHECK(FormatSummaryJson(sum).find("\"known_game_q\":\"0x1fc7348aeb0\",\"fg_on_game_queue\":true") != std::string::npos);
			sum.knownGameQ = kPresents;
			CHECK(!sum.FgOnGameQueue() && FormatSummaryJson(sum).find("\"fg_on_game_queue\":false") != std::string::npos);
		}
		// 3ab. 2x is only 2x if no frame asked for more: 3 evaluations of a pair in one submit stay that way
		{
			auto evs = makeValidStream(5u, 1u);
			const Summary sum = Classify(evs.data(), evs.size(), 5u, true, true);
			CHECK(std::strcmp(DecideArm(sum, evs.data(), evs.size(), false).reason, "2x") == 0);
			ProbeEvent start{};
			start.kind = EventKind::EvalStart; start.evalIndex = 1u; start.evalCount = 1u;
			evs.push_back(start);
			CHECK(std::strcmp(DecideArm(sum, evs.data(), evs.size(), false).reason, "2x") == 0);
			evs.back().evalCount = 3u;
			CHECK(std::strcmp(DecideArm(sum, evs.data(), evs.size(), false).reason, "one_submit") == 0);
		}
		// 3ac. Another window after the first one is as long as it was
		{
			WindowState w{};
			w.Configure(5u, 3u, 100u);
			bool hitCap = false;
			for (int round = 0; round < 2; ++round)
			{
				uint32_t frames = 0u;
				while (w.OnRealFrameStart() != WindowState::Transition::Finished && frames < 100u)
				{
					++frames;
					w.TryConsumeLine(hitCap);
				}
				CHECK(frames == 3u + 5u && w.done && w.capturedFrames == 5u && w.linesEmitted == 5u);
				CHECK(w.OnRealFrameStart() == WindowState::Transition::None);
				w.Restart();
				CHECK(!w.done && !w.active && w.captureFrames == 5u && w.warmupTarget == 3u && w.maxLines == 100u);
			}
		}
		// 3a. Fail condition 0: crash-latched
		{
			const auto evs = makeValidStream(5u, 2u);
			const Summary sum = Classify(evs.data(), evs.size(), 5u, true, true);
			const ArmDecision dec = DecideArm(sum, evs.data(), evs.size(), true);
			CHECK(!dec.shouldArm && std::strcmp(dec.reason, "latched") == 0);
		}
		// 3b. Fail condition 1: same_queue
		{
			const auto evs = makeValidStream(5u, 2u);
			Summary sum = Classify(evs.data(), evs.size(), 5u, true, true);
			sum.sameQueue = true;
			const ArmDecision dec = DecideArm(sum, evs.data(), evs.size(), false);
			CHECK(!dec.shouldArm && std::strcmp(dec.reason, "same_queue") == 0);
		}
		// 3c. Fail condition 2: no_fences (missing fenceA / fenceB / !gameWaitsB)
		{
			const auto evs = makeValidStream(5u, 2u);
			Summary sum = Classify(evs.data(), evs.size(), 5u, true, true);
			sum.fenceA = 0u;
			CHECK(!DecideArm(sum, evs.data(), evs.size(), false).shouldArm);
			CHECK(std::strcmp(DecideArm(sum, evs.data(), evs.size(), false).reason, "no_fences") == 0);
			sum = Classify(evs.data(), evs.size(), 5u, true, true);
			sum.fenceB = 0u;
			CHECK(std::strcmp(DecideArm(sum, evs.data(), evs.size(), false).reason, "no_fences") == 0);
			sum = Classify(evs.data(), evs.size(), 5u, true, true);
			sum.gameWaitsB = false;
			CHECK(std::strcmp(DecideArm(sum, evs.data(), evs.size(), false).reason, "no_fences") == 0);
		}
		// 3d. Fail condition 3: pattern != ABSerial
		{
			const auto evs = makeValidStream(5u, 2u);
			Summary sum = Classify(evs.data(), evs.size(), 5u, true, true);
			sum.pattern = Pattern::ABPerEvalSerial;
			const ArmDecision dec = DecideArm(sum, evs.data(), evs.size(), false);
			CHECK(!dec.shouldArm && std::strcmp(dec.reason, "pattern") == 0);
		}
		// 3e. Fail condition 4: 2x (avg < 2 evals per pair)
		{
			const auto evs = makeValidStream(5u, 1u);
			const Summary sum = Classify(evs.data(), evs.size(), 5u, true, true);
			const ArmDecision dec = DecideArm(sum, evs.data(), evs.size(), false);
			CHECK(!dec.shouldArm && std::strcmp(dec.reason, "2x") == 0);
		}
		// 3f. Fail condition 5: value_mismatch (Wait(B, v) != preceding Signal(A, v))
		{
			auto evs = makeValidStream(3u, 2u);
			Summary sum = Classify(evs.data(), evs.size(), 3u, true, true);
			// Corrupt the last gameQ Wait(B, 3) to value 99
			evs.back().value = 99u;
			const ArmDecision dec = DecideArm(sum, evs.data(), evs.size(), false);
			CHECK(!dec.shouldArm && std::strcmp(dec.reason, "value_mismatch") == 0);
		}
		// 3g. Fail condition 6: b_not_on_fgq (B signaled on another queue or from CPU)
		{
			auto evs = makeValidStream(3u, 2u);
			const Summary sum = Classify(evs.data(), evs.size(), 3u, true, true);
			evs.push_back(mkEv(EventKind::Signal, kOtherQ, QueueType::Copy, kFenceB, 4u));
			const ArmDecision decOther = DecideArm(sum, evs.data(), evs.size(), false);
			CHECK(!decOther.shouldArm && std::strcmp(decOther.reason, "b_not_on_fgq") == 0);

			auto evsCpu = makeValidStream(3u, 2u);
			evsCpu.push_back(mkEv(EventKind::CpuSignal, 0u, QueueType::Cpu, kFenceB, 4u));
			const ArmDecision decCpu = DecideArm(sum, evsCpu.data(), evsCpu.size(), false);
			CHECK(!decCpu.shouldArm && std::strcmp(decCpu.reason, "b_not_on_fgq") == 0);
		}

		// 4. Value State Machine
		// 4a. Normal: Wait A=N, eval 1 (3x), release N; arm crash latch on 1st release
		{
			StateMachine sm{};
			CHECK(!sm.ShouldRewriteGameWaitB());
			sm.Arm(10u);
			CHECK(sm.ShouldRewriteGameWaitB());
			sm.OnFgWaitA(11u);
			const auto s1 = sm.OnEvalSubmit(1u, 2u, true, 10u);
			CHECK(s1.shouldSignalF && s1.signalValue == 11u && s1.armCrashLatchNow && !s1.disarmedNow);
			CHECK(sm.stats.releasedEarly == 1u && sm.lastSignaledF == 11u);
			// Eval 2 does not re-signal F
			const auto s2 = sm.OnEvalSubmit(2u, 2u, true, 10u);
			CHECK(!s2.shouldSignalF);
			// Normal B=11 signal does not re-signal F (already at 11)
			const auto mb = sm.OnBSignalObserved(kFgQ, kFgQ, false, 11u);
			CHECK(!mb.shouldSignalF && !mb.disarmedNow && sm.stats.releasedByB == 0u);
		}
		// 4b. Missing InputsCaptured -> skipped_no_capture, no disarm, B releases normally
		{
			StateMachine sm{};
			sm.Arm(10u);
			sm.OnFgWaitA(11u);
			const auto s1 = sm.OnEvalSubmit(1u, 2u, false, 10u);
			CHECK(!s1.shouldSignalF && !s1.disarmedNow && sm.armed && sm.stats.skippedNoCapture == 1u);
			const auto mb = sm.OnBSignalObserved(kFgQ, kFgQ, false, 11u);
			CHECK(mb.shouldSignalF && mb.signalValue == 11u && sm.stats.releasedByB == 1u);
		}
		// 4c. B arrives before eval K -> F never goes backwards
		{
			StateMachine sm{};
			sm.Arm(10u);
			sm.OnFgWaitA(11u);
			const auto s1 = sm.OnEvalSubmit(1u, 2u, true, 12u); // B->GetCompletedValue() already at 12
			CHECK(!s1.shouldSignalF && sm.lastSignaledF == 10u);
			const auto mc = sm.OnMirrorCpuComplete(12u);
			CHECK(mc.shouldSignalF && mc.signalValue == 12u && sm.stats.mirrorCpu == 1u);
			// Stale smaller value cannot pull F backwards
			CHECK(!sm.OnMirrorCpuComplete(11u).shouldSignalF);
		}
		// 4d. Mid-pair factor change -> disarm; mirror still advances F after disarm!
		{
			StateMachine sm{};
			sm.Arm(20u);
			sm.OnFgWaitA(21u);
			CHECK(!sm.OnEvalSubmit(1u, 5u, true, 20u).shouldSignalF); // 6x K=2, eval 1 does not release yet
			const auto s2 = sm.OnEvalSubmit(2u, 3u, true, 20u); // factor changed mid-pair (5 -> 3)
			CHECK(!s2.shouldSignalF && s2.disarmedNow && !sm.armed && !sm.ShouldRewriteGameWaitB());
			CHECK(sm.stats.disarms == 1u);
			// Mirror STILL runs after disarm!
			const auto mb = sm.OnBSignalObserved(kFgQ, kFgQ, false, 21u);
			CHECK(mb.shouldSignalF && mb.signalValue == 21u);
			const auto mc = sm.OnMirrorCpuComplete(22u);
			CHECK(mc.shouldSignalF && mc.signalValue == 22u);
		}
		// 4e. Runtime b_not_on_fgq + pending_mismatch disarm, and reset disarm
		{
			StateMachine sm{};
			sm.Arm(30u);
			sm.OnFgWaitA(31u);
			const auto mCpu = sm.OnBSignalObserved(0u, kFgQ, true, 31u);
			CHECK(mCpu.disarmedNow && mCpu.shouldSignalF && mCpu.signalValue == 31u && !sm.armed);

			StateMachine sm2{};
			sm2.Arm(40u);
			sm2.OnFgWaitA(41u);
			const auto mMis = sm2.OnBSignalObserved(kFgQ, kFgQ, false, 45u);
			CHECK(mMis.disarmedNow && mMis.shouldSignalF && mMis.signalValue == 45u && !sm2.armed);

			StateMachine sm3{};
			sm3.Arm(50u);
			sm3.OnFgWaitA(51u);
			CHECK(sm3.hasPendingN && sm3.SkipPair() && sm3.armed && !sm3.hasPendingN);
			CHECK(sm3.Disarm("reset") && !sm3.armed && !sm3.Disarm("reset"));
			CHECK(!sm3.SkipPair());
			CHECK(sm3.OnMirrorCpuComplete(51u).shouldSignalF);
		}
		// 4f. Crash latch clears + stats flush at 600 clean frames
		{
			StateMachine sm{};
			sm.Arm(0u);
			bool sawArm = false;
			bool sawClear = false;
			bool sawStats = false;
			for (uint64_t n = 1u; n <= kCrashLatchClearFrames; ++n)
			{
				sm.OnFgWaitA(n);
				const auto r = sm.OnEvalSubmit(1u, 2u, true, n - 1u);
				CHECK(r.shouldSignalF && r.signalValue == n);
				if (r.armCrashLatchNow) sawArm = true;
				if (r.clearCrashLatchNow) sawClear = true;
				if (r.shouldLogStats) sawStats = true;
			}
			CHECK(sawArm && sawClear && sawStats && sm.stats.releasedEarly == kCrashLatchClearFrames);
		}
		// 4g. O1a r2 route-gating & env parser (Overlap=0/1/2 + XEFG_OVERLAP_DLSSG)
		{
			CHECK(ParseOverlapEnv("2") == 2);
			CHECK(ParseOverlapEnv("all") == 2);
			CHECK(ParseOverlapEnv("both") == 2);
			CHECK(ParseOverlapEnv("dlssg") == 2);
			CHECK(ParseOverlapEnv("host") == 1);
			CHECK(ParseOverlapEnv("1") == 1);
			CHECK(ParseOverlapEnv("0") == 0);
			CHECK(ParseOverlapEnv("bogus") == -1);

			// Default off: both routes off
			CHECK(!IsOverlapEnabledForRoute(0, -1, /*isHost=*/true));
			CHECK(!IsOverlapEnabledForRoute(0, -1, /*isHost=*/false));
			// Overlap=1 / XEFG_OVERLAP=1: host ONLY, DLSS-G stays off
			CHECK(IsOverlapEnabledForRoute(1, -1, /*isHost=*/true));
			CHECK(!IsOverlapEnabledForRoute(1, -1, /*isHost=*/false));
			// Overlap=2 / XEFG_OVERLAP=2: host + DLSS-G
			CHECK(IsOverlapEnabledForRoute(2, -1, /*isHost=*/true));
			CHECK(IsOverlapEnabledForRoute(2, -1, /*isHost=*/false));
			// XEFG_OVERLAP_DLSSG=1 enables DLSS-G even when Overlap=0, without turning on host
			CHECK(!IsOverlapEnabledForRoute(0, 1, /*isHost=*/true));
			CHECK(IsOverlapEnabledForRoute(0, 1, /*isHost=*/false));
			// XEFG_OVERLAP_DLSSG=0 disables DLSS-G even when Overlap=2, keeping host on
			CHECK(IsOverlapEnabledForRoute(2, 0, /*isHost=*/true));
			CHECK(!IsOverlapEnabledForRoute(2, 0, /*isHost=*/false));
		}
		// 4h. JSON formatters (host:true and host:false)
		{
			const auto offHost = FormatOffJson("b_not_on_fgq", true);
			CHECK(offHost.find("\"host\":true") != std::string::npos);
			CHECK(offHost.find("\"reason\":\"b_not_on_fgq\"") != std::string::npos);
			const auto offDlssg = FormatOffJson("same_queue", false);
			CHECK(offDlssg.find("\"host\":false") != std::string::npos);
			CHECK(offDlssg.find("\"reason\":\"same_queue\"") != std::string::npos);

			const auto armHost = FormatArmedJson(kGameQ, kFgQ, kFenceA, kFenceB, 1u, true);
			CHECK(armHost.find("\"state\":\"armed\"") != std::string::npos);
			CHECK(armHost.find("\"host\":true") != std::string::npos);
			const auto armDlssg = FormatArmedJson(kGameQ, kFgQ, kFenceA, kFenceB, 1u, false);
			CHECK(armDlssg.find("\"state\":\"armed\"") != std::string::npos);
			CHECK(armDlssg.find("\"host\":false") != std::string::npos);

			const auto disDlssg = FormatDisarmJson("interp_disabled", false);
			CHECK(disDlssg.find("\"host\":false") != std::string::npos);
			CHECK(disDlssg.find("\"reason\":\"interp_disabled\"") != std::string::npos);

			Stats st{ 10u, 2u, 1u, 3u, 1u };
			const auto stHost = FormatStatsJson(st, true);
			CHECK(stHost.find("\"host\":true") != std::string::npos);
			CHECK(stHost.find("\"skipped_no_capture\":3") != std::string::npos);
			const auto stDlssg = FormatStatsJson(st, false);
			CHECK(stDlssg.find("\"host\":false") != std::string::npos);
			CHECK(stDlssg.find("\"released_early\":10") != std::string::npos);
		}
		// 4i. P0 CaptureList: 3-slot ring invariant + O1a DLSS-G yield (Host unaffected)
		{
			CHECK(game_reads_done::kFrameSlotCount == 3u);
			uint32_t cur = 0u;
			for (uint32_t step = 0u; step < 9u; ++step)
			{
				const uint32_t prev = game_reads_done::PrevFrameSlot(cur);
				const uint32_t next = game_reads_done::NextFrameSlot(cur);
				CHECK(next != cur && next != prev && prev != cur);
				CHECK(game_reads_done::PrevFrameSlot(next) == cur);
				cur = next;
			}
			CHECK(game_reads_done::ShouldUseCaptureList(/*hasCaptureList=*/true, /*isCopyCmdList=*/false));
			CHECK(!game_reads_done::ShouldUseCaptureList(/*hasCaptureList=*/false, /*isCopyCmdList=*/false));
			CHECK(!game_reads_done::ShouldUseCaptureList(/*hasCaptureList=*/true, /*isCopyCmdList=*/true));
			// OptiScaler CaptureList yields O1a DLSS-G even when mode=2 or env=1, but never affects Host
			CHECK(!IsOverlapEnabledForRoute(2, -1, /*isHost=*/false, /*optiScalerCaptureListSeen=*/true));
			CHECK(!IsOverlapEnabledForRoute(2, 1, /*isHost=*/false, /*optiScalerCaptureListSeen=*/true));
			CHECK(IsOverlapEnabledForRoute(2, -1, /*isHost=*/true, /*optiScalerCaptureListSeen=*/true));
			CHECK(IsOverlapEnabledForRoute(1, -1, /*isHost=*/true, /*optiScalerCaptureListSeen=*/true));
			CHECK(FormatOffJson("optiscaler_overlap", false) ==
			      "overlap {\"state\":\"off\",\"host\":false,\"reason\":\"optiscaler_overlap\"}");
		}
		// 4j. P1 (cde463f): 32-frame provider stack classification & CalledFrom fallback for PSO/RootSig hooks
		{
			using xefg_cuda_policy::ProviderCallerKind;
			using xefg_cuda_policy::ClassifyProviderStack;
			constexpr uintptr_t kProvBeg = 0x100000u, kProvEnd = 0x200000u;
			constexpr uintptr_t kWrapBeg = 0x300000u, kWrapEnd = 0x400000u;
			constexpr uintptr_t kOverlay = 0x500000u;
			CHECK(xefg_cuda_policy::kProviderStackWalkDepth == 32u);
			// Direct provider caller -> ProviderStrict
			CHECK(ClassifyProviderStack(kProvBeg + 0x10u, nullptr, 0u, kProvBeg, kProvEnd, kWrapBeg, kWrapEnd) == ProviderCallerKind::ProviderStrict);
			// Wrapper directly wrapping provider -> ProviderStrict
			const uintptr_t wrapFrames[3] = { kWrapBeg + 0x10u, kWrapBeg + 0x20u, kProvBeg + 0x40u };
			CHECK(ClassifyProviderStack(kWrapBeg + 0x10u, wrapFrames, 3u, kProvBeg, kProvEnd, kWrapBeg, kWrapEnd) == ProviderCallerKind::ProviderStrict);
			// Deep layered stack (provider at frame 24 > old 16-frame limit) -> ProviderLayered
			uintptr_t deepFrames[32]{};
			for (size_t i = 0; i < 32u; ++i) deepFrames[i] = kOverlay + i * 0x10u;
			deepFrames[24] = kProvBeg + 0x80u;
			CHECK(ClassifyProviderStack(kOverlay, deepFrames, 32u, kProvBeg, kProvEnd, kWrapBeg, kWrapEnd) == ProviderCallerKind::ProviderLayered);
			// Non-provider stack without fallback -> Other
			deepFrames[24] = kOverlay + 0x999u;
			CHECK(ClassifyProviderStack(kOverlay, deepFrames, 32u, kProvBeg, kProvEnd, kWrapBeg, kWrapEnd, false) == ProviderCallerKind::Other);
			// CalledFrom(gProviderModule) fallback -> ProviderLayered
			CHECK(ClassifyProviderStack(kOverlay, deepFrames, 32u, kProvBeg, kProvEnd, kWrapBeg, kWrapEnd, true) == ProviderCallerKind::ProviderLayered);
		}
		// 4k. P2 (7b98268): process-wide XeFG Init window gating & outside-init skip log formatting
		{
			using xefg_cuda_policy::ShouldRecognizePsoInInitWindow;
			using xefg_cuda_policy::NextInitDepthOnEnter;
			using xefg_cuda_policy::NextInitDepthOnExit;
			using xefg_cuda_policy::ShouldOpenHostInitWindow;
			using xefg_cuda_policy::FormatPsoOutsideInitLogFields;
			using xefg_cuda_policy::FormatPsoHookLogJson;
			using xefg_cuda_policy::PsoHookDiagnosticFields;
			CHECK(!ShouldRecognizePsoInInitWindow(0u));
			CHECK(ShouldRecognizePsoInInitWindow(1u));
			CHECK(ShouldRecognizePsoInInitWindow(2u));
			CHECK(NextInitDepthOnEnter(0u) == 1u);
			CHECK(NextInitDepthOnEnter(1u) == 2u);
			CHECK(NextInitDepthOnEnter(0xFFFFFFFFu) == 0xFFFFFFFFu);
			CHECK(NextInitDepthOnExit(2u) == 1u);
			CHECK(NextInitDepthOnExit(1u) == 0u);
			CHECK(NextInitDepthOnExit(0u) == 0u); // underflow guard
			CHECK(ShouldOpenHostInitWindow(/*hostAttached=*/true, /*eatBindOk=*/true));
			CHECK(!ShouldOpenHostInitWindow(/*hostAttached=*/false, /*eatBindOk=*/true));
			CHECK(!ShouldOpenHostInitWindow(/*hostAttached=*/true, /*eatBindOk=*/false));
			const std::string skipLog = FormatPsoOutsideInitLogFields("compute", 12345u, true, true, "libxess_fg.dll+0x1234");
			CHECK(skipLog == "\"reason\":\"outside_init\",\"api\":\"compute\",\"bytes\":12345,\"layer_sized\":true,\"second_xefg_module\":true,\"caller\":\"libxess_fg.dll+0x1234\"");
			PsoHookDiagnosticFields f0{};
			CHECK(FormatPsoHookLogJson(f0).find("\"outside_init\"") == std::string::npos);
			PsoHookDiagnosticFields f1{};
			f1.outsideInit = 7u;
			CHECK(FormatPsoHookLogJson(f1).find(",\"outside_init\":7}") != std::string::npos);
		}
		// 4l. C1b (FakeMichau / Delta-FG build 31): batched OutputReal capture + mid-pair MFG sequence guard
		{
			using VulkanPolicy::FirstOutputWaits;
			// The first generated frame's own texture isn't made where the frame goes straight into the game's picture
			CHECK(FirstOutputWaits(2u, 1u, false, false) && FirstOutputWaits(3u, 1u, false, true)); // that is decided further down
			CHECK(FirstOutputWaits(3u, 2u, false, true) && FirstOutputWaits(3u, 3u, false, true)); // it was: none for the others' calls either
			CHECK(!FirstOutputWaits(3u, 2u, false, false)); // it wasn't: they give XeFG the list with it in
			CHECK(!FirstOutputWaits(1u, 1u, false, false)); // 2x has decided already
			CHECK(!FirstOutputWaits(3u, 1u, true, false) && !FirstOutputWaits(3u, 2u, true, true)); // the Vulkan bridge writes to all of them

			using VulkanPolicy::ShouldBatchOutputRealWithCapture;
			using VulkanPolicy::ShouldInterruptMfgPair;
			// Batching OutputReal into CaptureRealFrame's FlushCaptureCopies
			CHECK(ShouldBatchOutputRealWithCapture(true, false, 1u, true, false, true));
			CHECK(!ShouldBatchOutputRealWithCapture(false, false, 1u, true, false, true)); // no outputReal
			CHECK(!ShouldBatchOutputRealWithCapture(true, true, 1u, true, false, true));   // aliases backbuffer
			CHECK(!ShouldBatchOutputRealWithCapture(true, false, 2u, true, false, true));  // later eval
			CHECK(!ShouldBatchOutputRealWithCapture(true, false, 1u, false, false, true)); // interp off
			CHECK(!ShouldBatchOutputRealWithCapture(true, false, 1u, true, true, true));   // CaptureList present (P0)
			CHECK(!ShouldBatchOutputRealWithCapture(true, false, 1u, true, false, false)); // missing depth/mvecs
			// Mid-pair sequence consistency guard
			CHECK(!ShouldInterruptMfgPair(1u, 2u, 0u, 0u, true));  // frameIndex == 1 never mid-pair
			CHECK(!ShouldInterruptMfgPair(2u, 2u, 2u, 2u, false)); // normal 3x eval 2
			CHECK(!ShouldInterruptMfgPair(2u, 3u, 3u, 2u, false)); // normal 4x eval 2
			CHECK(!ShouldInterruptMfgPair(3u, 3u, 3u, 3u, false)); // normal 4x eval 3
			CHECK(ShouldInterruptMfgPair(2u, 2u, 2u, 2u, true));   // mid-pair DLSSG.Reset
			CHECK(ShouldInterruptMfgPair(2u, 3u, 2u, 2u, false));  // multiplier changed mid-pair
			CHECK(ShouldInterruptMfgPair(2u, 2u, 0u, 2u, false));  // no published pair
			CHECK(ShouldInterruptMfgPair(3u, 3u, 3u, 2u, false));  // skipped index 2
			CHECK(ShouldInterruptMfgPair(2u, 3u, 3u, 3u, false));  // repeated index 2
		}
		// 4m. P3 (upstream FakeMichau NetworkPort::Release(device)): padded splat pair device release policy
		{
			using xefg_splat_policy::ShouldReleasePaddedSplatEntry;
			using xefg_splat_policy::ShouldResetPaddedSplatFailedMask;
			const uintptr_t devA = 0x1000u;
			const uintptr_t devB = 0x2000u;
			CHECK(ShouldReleasePaddedSplatEntry(devA, devA, devA));  // exact match
			CHECK(ShouldReleasePaddedSplatEntry(devA, devB, devB));  // GetDevice() owner match (wrapped device)
			CHECK(ShouldReleasePaddedSplatEntry(devA, 0u, devA));    // creation device match
			CHECK(ShouldReleasePaddedSplatEntry(devA, devA, 0u));    // nullptr target releases all
			CHECK(!ShouldReleasePaddedSplatEntry(devA, devA, devB)); // other device untouched
			CHECK(!ShouldReleasePaddedSplatEntry(0u, 0u, devA));     // unknown owner != non-null target
			CHECK(ShouldResetPaddedSplatFailedMask(0u, 1u));         // released last entry -> reset failed mask
			CHECK(!ShouldResetPaddedSplatFailedMask(1u, 1u));        // other device entries remain
			CHECK(!ShouldResetPaddedSplatFailedMask(0u, 0u));        // nothing released
		}
		// 4n. P4 V3: Vulkan in-frame DP4A dot port gate (conservative Fallback), storage offset alignment, and dispatch tables
		{
			using VulkanDp4aPolicy::VulkanDotSupportInput;
			using VulkanDp4aPolicy::ResolveVulkanDotSupport;
			using VulkanDp4aPolicy::VulkanDotPortGateInput;
			using VulkanDp4aPolicy::ResolveVulkanDotPortGate;
			using VulkanDp4aPolicy::ParseDp4aManifestJson;
			using VulkanDp4aPolicy::Dp4aManifest;
			using xefg_dp4a_perf::DotSupportLevel;

			// Storage buffer offset alignment guard (> 64 breaks U-Net params+64 root SRV offset)
			VulkanDotSupportInput sup{};
			sup.hasDevice = true;
			sup.dot4x8SignedAccelerated = true;
			sup.subgroupSizeControl = true;
			sup.computeFullSubgroups = true;
			sup.requiredSubgroupComputeStage = true;
			sup.minSubgroupSize = 32u;
			sup.maxSubgroupSize = 64u;
			sup.vendorId = 0x1002u;
			sup.amdArch = VulkanPolicy::AmdArch::Rdna2;
			sup.payloadReady = true;
			sup.selfTestState = VulkanDp4aPolicy::SelfTestState::Passed;
			sup.minStorageBufferOffsetAlignment = 64u;
			CHECK(ResolveVulkanDotSupport(sup).level == DotSupportLevel::Preferred);
			sup.minStorageBufferOffsetAlignment = 16u;
			CHECK(ResolveVulkanDotSupport(sup).level == DotSupportLevel::Preferred);
			sup.minStorageBufferOffsetAlignment = 128u;
			{
				const auto d128 = ResolveVulkanDotSupport(sup);
				CHECK(d128.level == DotSupportLevel::None);
				CHECK(std::strcmp(d128.reason, "storage_offset_align_gt_64") == 0);
			}
			sup.minStorageBufferOffsetAlignment = 256u;
			CHECK(ResolveVulkanDotSupport(sup).level == DotSupportLevel::None);

			// VulkanDotPortGate: active ONLY on Dp4aPerformance + Model 18; Fallback stays strictly conservative
			VulkanDotPortGateInput gate{};
			gate.effectivePath = xefg_dp4a_perf::kPathDp4aPerformance;
			gate.model = xefg_dp4a_perf::kDp4aModel;
			gate.dotSupport = DotSupportLevel::Preferred;
			gate.waveSize = 32u;
			gate.payloadReady = true;
			gate.hasDispatchTables = true;
			{
				const auto g = ResolveVulkanDotPortGate(gate);
				CHECK(g.active);
				CHECK(g.waveSize == 32u);
				CHECK(std::strcmp(g.reason, "vk_dot_preferred") == 0);
			}
			{
				auto g64 = gate;
				g64.dotSupport = DotSupportLevel::Usable;
				g64.waveSize = 64u;
				const auto r = ResolveVulkanDotPortGate(g64);
				CHECK(r.active);
				CHECK(r.waveSize == 64u);
				CHECK(std::strcmp(r.reason, "vk_dot_usable") == 0);
			}
			// Fallback MUST remain conservative (off)
			{
				auto fb = gate;
				fb.effectivePath = xefg_dp4a_perf::kPathFallback;
				const auto r = ResolveVulkanDotPortGate(fb);
				CHECK(!r.active);
				CHECK(r.waveSize == 0u);
				CHECK(std::strcmp(r.reason, "other_path") == 0);
			}
			{
				auto autoP = gate;
				autoP.effectivePath = 0; // Path::Auto
				CHECK(!ResolveVulkanDotPortGate(autoP).active);
			}
			// Model 16's U-Net, with the setting: on its own paths, too, but not in place of matrix cores
			{
				auto unet = gate;
				unet.model = 16;
				CHECK(!ResolveVulkanDotPortGate(unet).active);
				unet.model16UNet = true;
				for (const int32_t path : { 0, 4, 5 })
				{
					unet.effectivePath = path;
					unet.matrixCores = false;
					CHECK(ResolveVulkanDotPortGate(unet).active);
					unet.matrixCores = true;
					CHECK(!ResolveVulkanDotPortGate(unet).active && std::strcmp(ResolveVulkanDotPortGate(unet).reason, "matrix_cores") == 0);
				}
				unet.model = xefg_dp4a_perf::kDp4aModel;
				CHECK(ResolveVulkanDotPortGate(unet).active);
			}
			{
				auto otherModel = gate;
				otherModel.model = 14;
				const auto r = ResolveVulkanDotPortGate(otherModel);
				CHECK(!r.active);
				CHECK(std::strcmp(r.reason, "other_model") == 0);
			}
			{
				auto y = gate;
				y.yielded = true;
				CHECK(!ResolveVulkanDotPortGate(y).active);
			}
			{
				auto envOff = gate;
				envOff.wholePathEnvDisabled = true;
				CHECK(!ResolveVulkanDotPortGate(envOff).active);
			}
			{
				auto portOff = gate;
				portOff.portEnvDisabled = true;
				CHECK(!ResolveVulkanDotPortGate(portOff).active);
			}
			{
				auto noPayload = gate;
				noPayload.payloadReady = false;
				CHECK(!ResolveVulkanDotPortGate(noPayload).active);
			}
			{
				auto noTables = gate;
				noTables.hasDispatchTables = false;
				CHECK(!ResolveVulkanDotPortGate(noTables).active);
			}
			{
				auto noDot = gate;
				noDot.dotSupport = DotSupportLevel::None;
				CHECK(!ResolveVulkanDotPortGate(noDot).active);
			}
			{
				auto badWave = gate;
				badWave.waveSize = 16u;
				CHECK(!ResolveVulkanDotPortGate(badWave).active);
			}

			// ParseDp4aManifestJson: conv_table + unet_table parsing and validation
			{
				const std::string sha64(64, 'a');
				const std::string sha64b(64, 'b');
				std::string json = "{";
				json += "\"schema_version\":1,";
				json += "\"root_signatures\":[{\"file\":\"port_conv_dot.rs\",\"bytes\":128,\"sha256\":\"" + sha64 + "\"}],";
				json += "\"spv_files\":{";
				json += "\"k_w32.spv\":{\"bytes\":400,\"sha256\":\"" + sha64 + "\",\"lanes\":32,\"rs_file\":\"port_conv_dot.rs\"},";
				json += "\"k_w64.spv\":{\"bytes\":400,\"sha256\":\"" + sha64b + "\",\"lanes\":64,\"rs_file\":\"port_conv_dot.rs\"}";
				json += "},";
				json += "\"variants\":{";
				json += "\"v32\":{\"file\":\"k_w32.spv\",\"rs_file\":\"port_conv_dot.rs\",\"lanes\":32},";
				json += "\"v64\":{\"file\":\"k_w64.spv\",\"rs_file\":\"port_conv_dot.rs\",\"lanes\":64}";
				json += "},";
				json += "\"non_conv\":[{\"name\":\"nc0\",\"file\":\"nc0.spv\",\"bytes\":200,\"dxil_sha256\":\"" + sha64 + "\",\"spv_sha256\":\"" + sha64b + "\"}],";
				const char* kinds[4] = { "Stride2In112", "In224", "Stride2In32", "In64" };
				json += "\"conv_table\":[";
				for (int w = 0; w < 2; ++w) {
					if (w) json += ",";
					json += "[";
					const char* vn = (w == 0 ? "v32" : "v64");
					const int lanes = (w == 0 ? 32 : 64);
					for (int k = 0; k < 4; ++k) {
						if (k) json += ",";
						json += "[";
						for (int sc = 0; sc < 3; ++sc) {
							if (sc) json += ",";
							json += "{\"layer\":\"" + std::string(kinds[k]) + "\",\"variant\":\"" + std::string(vn)
								+ "\",\"OC\":2,\"PX\":1,\"LANES\":" + std::to_string(lanes) + ",\"WAVES\":4,\"KSPLIT\":1}";
						}
						json += "]";
					}
					json += "]";
				}
				json += "],";
				json += "\"unet_table\":[";
				for (int w = 0; w < 2; ++w) {
					if (w) json += ",";
					json += "[";
					const char* vn = (w == 0 ? "v32" : "v64");
					const int lanes = (w == 0 ? 32 : 64);
					for (int sc = 0; sc < 3; ++sc) {
						if (sc) json += ",";
						json += "[";
						for (int l = 0; l < 12; ++l) {
							if (l) json += ",";
							const uint32_t oc = (w == 0 && sc == 2 && l == 4) ? 2u : 4u;
							const uint32_t tw = (w == 0 && sc == 2 && l == 4) ? 32u : 16u;
							const uint32_t osplit = (w == 0 && sc == 2 && l == 4) ? 2u : 1u;
							json += "{\"variant\":\"" + std::string(vn) + "\",\"OC\":" + std::to_string(oc)
								+ ",\"PX\":1,\"LANES\":" + std::to_string(lanes) + ",\"WAVES\":4,\"OSPLIT\":" + std::to_string(osplit)
								+ ",\"BSPLIT\":1,\"TW\":" + std::to_string(tw) + ",\"patch\":false,\"fused\":true}";
						}
						json += "]";
					}
					json += "]";
				}
				json += "]}";

				Dp4aManifest m{};
				std::string err;
				CHECK(ParseDp4aManifestJson(json, m, err));
				CHECK(m.tables.valid);
				CHECK(m.tables.conv[0][0][0].variant == "v32");
				CHECK(m.tables.conv[1][3][2].variant == "v64");
				CHECK(m.tables.conv[0][0][0].OC == 2u);
				CHECK(m.tables.conv[0][0][0].LANES == 32u);
				CHECK(m.tables.conv[1][3][2].LANES == 64u);
				CHECK(m.tables.unet[0][2][4].TW == 32u);
				CHECK(m.tables.unet[0][2][4].OC == 2u);
				CHECK(m.tables.unet[0][2][4].OSPLIT == 2u);
				CHECK(m.tables.unet[0][2][4].fused);
				CHECK(m.tables.unet[1][2][4].TW == 16u);
				CHECK(m.tables.unet[1][2][4].OC == 4u);

				// Unknown variant name inside dispatch table must fail closed
				std::string badJson = json;
				const size_t pos = badJson.find("\"variant\":\"v64\"");
				CHECK(pos != std::string::npos);
				badJson.replace(pos, 15u, "\"variant\":\"bad\"");
				Dp4aManifest mBad{};
				std::string errBad;
				CHECK(!ParseDp4aManifestJson(badJson, mBad, errBad));
			}
		}
		// 4o. P4 V4/V5: UNet L10 Small deterministic self-test CPU reference (+64 byte Bias offset, LO=-128 clamp)
		{
			using VulkanDp4aPolicy::UNetL10SmallTest::BuildDeterministicCase;
			using VulkanDp4aPolicy::UNetL10SmallTest::CompareOutput;
			const auto tc = BuildDeterministicCase();
			CHECK(VulkanDp4aPolicy::UNetL10SmallTest::kBiasByteOffset == 64u);
			CHECK(tc.pushConstants[0] == 4u && tc.pushConstants[1] == 4u && tc.pushConstants[2] == 6u);
			CHECK(tc.pushConstants[4] == 6u && tc.pushConstants[5] == 6u);
			CHECK(tc.pushConstants[6] == 4u && tc.pushConstants[7] == 4u && tc.pushConstants[8] == 6u);
			CHECK(tc.input.size() == 36u * 4u);
			CHECK(tc.weights.size() == 9u * 64u);
			CHECK(tc.params.size() == 32u);
			CHECK(tc.expectedOut.size() == 36u * 4u);
			// Halo rows/cols must remain 0; interior must have non-zero + both positive and negative signed bytes
			bool hasNonZero = false, hasNegative = false, hasPositive = false;
			for (uint32_t py = 0u; py < 6u; ++py) {
				for (uint32_t px = 0u; px < 6u; ++px) {
					const bool halo = (py == 0u || py == 5u || px == 0u || px == 5u);
					for (uint32_t q = 0u; q < 4u; ++q) {
						const uint32_t w = tc.expectedOut[(py * 6u + px) * 4u + q];
						if (halo) {
							CHECK(w == 0u);
						} else if (w != 0u) {
							hasNonZero = true;
							for (uint32_t c = 0u; c < 4u; ++c) {
								const int8_t b = static_cast<int8_t>((w >> (8u * c)) & 0xFFu);
								if (b < 0) hasNegative = true;
								if (b > 0) hasPositive = true;
							}
						}
					}
				}
			}
			CHECK(hasNonZero && hasNegative && hasPositive);
			const auto okCmp = CompareOutput(tc.expectedOut.data(), tc.expectedOut.size(), tc.expectedOut);
			CHECK(okCmp.ok && okCmp.mismatches == 0u && okCmp.checkedWords == 64u);
			auto mutated = tc.expectedOut;
			mutated[(1u * 6u + 1u) * 4u] ^= 0x00010000u;
			const auto badCmp = CompareOutput(mutated.data(), mutated.size(), tc.expectedOut);
			CHECK(!badCmp.ok && badCmp.mismatches == 1u && badCmp.firstMismatchWord == 28u);
		}
	}


	// W1: DeltaWarp (program 7423) 16-binding map, manifest SHA-256 verification, gate truth table & UI labels
	{
		using namespace VulkanPolicy;

		// 1. Exact 16-binding remap table
		CHECK(kDeltaWarpProgramId == 7423u);
		CHECK(kDeltaWarpPushConstantBytes == 204u);
		CHECK(std::string_view(kDeltaWarpDxilSha256) == "4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26");
		CHECK(kDeltaWarpBindingMap.size() == 16u);
		static constexpr uint32_t kExpectedFork[16] = {
			0u, 2u, 3u, 4u, 5u, 6u, 8u, 64u, 65u, 66u, 67u, 68u, 130u, 131u, 132u, 192u
		};
		std::array<uint32_t, 16> mappedFork{};
		for (size_t i = 0; i < 16u; ++i) mappedFork[i] = kDeltaWarpBindingMap[i].forkBinding;
		std::sort(mappedFork.begin(), mappedFork.end());
		for (size_t i = 0; i < 16u; ++i) CHECK(mappedFork[i] == kExpectedFork[i]);

		// 2. Real third_party/delta_fg/manifest.json and DeltaWarp7423.spv SHA-256 verification
		{
			std::ifstream mf("../../third_party/delta_fg/manifest.json", std::ios::binary);
			CHECK(mf.good());
			std::string mfText((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
			DeltaWarpManifest parsed{};
			CHECK(ParseDeltaWarpManifestJson(mfText, parsed));
			CHECK(parsed.valid && parsed.program == 7423u && parsed.pushConstantBytes == 204u);
			CHECK(parsed.spvFile == "DeltaWarp7423.spv");

			std::ifstream sf("../../third_party/delta_fg/" + parsed.spvFile, std::ios::binary);
			CHECK(sf.good());
			std::vector<uint8_t> spvBytes((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
			CHECK(spvBytes.size() == parsed.bytes);
			uint32_t magic = 0u;
			if (spvBytes.size() >= 4u) std::memcpy(&magic, spvBytes.data(), 4u);
			CHECK(IsValidSpirvBlob(spvBytes.size(), magic));

			auto sha256Hex = [](const uint8_t* data, size_t len) -> std::string {
				static constexpr uint32_t k[64] = {
					0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
					0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
					0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
					0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
					0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
					0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
					0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
					0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
				};
				auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); };
				uint32_t h[8] = {
					0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
					0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
				};
				std::vector<uint8_t> msg(data, data + len);
				msg.push_back(0x80u);
				while ((msg.size() % 64u) != 56u) msg.push_back(0u);
				const uint64_t bitLen = uint64_t(len) * 8u;
				for (int i = 7; i >= 0; --i) msg.push_back(uint8_t((bitLen >> (i * 8)) & 0xFFu));
				for (size_t off = 0; off < msg.size(); off += 64u) {
					uint32_t w[64];
					for (int i = 0; i < 16; ++i)
						w[i] = (uint32_t(msg[off + i*4]) << 24) | (uint32_t(msg[off + i*4 + 1]) << 16) |
						       (uint32_t(msg[off + i*4 + 2]) << 8) | uint32_t(msg[off + i*4 + 3]);
					for (int i = 16; i < 64; ++i) {
						uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
						uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
						w[i] = w[i-16] + s0 + w[i-7] + s1;
					}
					uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
					for (int i = 0; i < 64; ++i) {
						uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
						uint32_t ch = (e & f) ^ ((~e) & g);
						uint32_t t1 = hh + S1 + ch + k[i] + w[i];
						uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
						uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
						uint32_t t2 = S0 + maj;
						hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
					}
					h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
				}
				static constexpr char hex[] = "0123456789abcdef";
				std::string out; out.reserve(64);
				for (uint32_t v : h)
					for (int i = 7; i >= 0; --i) out.push_back(hex[(v >> (i * 4)) & 0xFu]);
				return out;
			};
			CHECK(sha256Hex(spvBytes.data(), spvBytes.size()) == parsed.spvSha256);

			// Malformed / tampered manifests fail closed
			DeltaWarpManifest bad{};
			CHECK(!ParseDeltaWarpManifestJson("{}", bad));
			CHECK(!ParseDeltaWarpManifestJson(R"({"program":7417,"dxil_sha256":"4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26","spv_file":"DeltaWarp7423.spv","spv_sha256":"0000000000000000000000000000000000000000000000000000000000000000","bytes":80,"push_constant_bytes":204})", bad));
			CHECK(!ParseDeltaWarpManifestJson(R"({"program":7423,"dxil_sha256":"4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26","spv_file":"../escape.spv","spv_sha256":"0000000000000000000000000000000000000000000000000000000000000000","bytes":80,"push_constant_bytes":204})", bad));
		}

		// 3. Gate truth table
		DeltaWarpGateInput base{};
		base.vendorId = 0x1002u;
		base.driverId = kDeltaWarpDriverMesaRadv;
		base.apiVersion = kDeltaWarpMinApiVersion;
		base.maxPushConstantsSize = 256u;
		base.storageImageWriteWithoutFormat = true;
		base.minSubgroupSize = 32u;
		base.maxSubgroupSize = 64u;
		base.requiredSubgroupComputeStage = true;
		base.dotPreferred = true;
		base.iniEnabled = true;
		base.envOverride = nullptr;

		// VulkanWarpAnyAmd: other drivers and GPUs only when asked for, other vendors' as well (Delta-FG has no such condition since
		// Build 70), never after a crash there
		{
			auto win = base; win.driverId = 1u; // VK_DRIVER_ID_AMD_PROPRIETARY
			const auto reason = [](const DeltaWarpGateInput& in) { return std::string_view(ResolveDeltaWarpGate(in).reason); };
			CHECK(reason(win) == "not_radv");
			win.envOverride = "1";
			CHECK(reason(win) == "not_radv");
			win.allowUntested = true;
			CHECK(ResolveDeltaWarpGate(win).enabled && reason(win) == "ok_untested");
			win.crashLatched = true;
			CHECK(!ResolveDeltaWarpGate(win).enabled && reason(win) == "latched");
			auto rdna3 = base; rdna3.dotPreferred = false; rdna3.dotAccelerated = true;
			CHECK(reason(rdna3) == "dot_not_preferred");
			rdna3.allowUntested = true;
			CHECK(ResolveDeltaWarpGate(rdna3).enabled && reason(rdna3) == "ok_untested");
			rdna3.dotAccelerated = false;
			CHECK(reason(rdna3) == "dot_not_preferred");
			auto tested = base; tested.allowUntested = tested.crashLatched = true; // the latch of W1c leaves the tested warp alone
			CHECK(ResolveDeltaWarpGate(tested).enabled && reason(tested) == "ok");
			for (const uint32_t vendor : {0x10DEu, 0x8086u})
			{
				auto other = base; other.vendorId = vendor; other.driverId = 4u; other.dotPreferred = false; other.dotAccelerated = true;
				CHECK(reason(other) == "not_amd");
				other.allowUntested = true;
				CHECK(ResolveDeltaWarpGate(other).enabled && reason(other) == "ok_untested");
				other.driverId = kDeltaWarpDriverMesaRadv; other.dotPreferred = true; // no vendor but AMD counts as tested
				CHECK(reason(other) == "ok_untested");
				other.minSubgroupSize = 8u; other.maxSubgroupSize = 16u;
				CHECK(reason(other) == "no_subgroup32");
				// A driver that draws on the CPU has neither those lanes nor fast dot products, and is let through for its picture
				other.dotPreferred = other.dotAccelerated = other.requiredSubgroupComputeStage = false; other.maxSubgroupSize = 8u; other.softwareDevice = true;
				CHECK(ResolveDeltaWarpGate(other).enabled && reason(other) == "ok_untested");
				other.crashLatched = true;
				CHECK(reason(other) == "latched");
				other.crashLatched = other.allowUntested = false;
				CHECK(!ResolveDeltaWarpGate(other).enabled);
				other = base; other.vendorId = vendor; other.allowUntested = other.crashLatched = true;
				CHECK(!ResolveDeltaWarpGate(other).enabled && reason(other) == "latched");
				other.iniEnabled = false; // the option for the warp itself stays the one that turns it on
				CHECK(!ResolveDeltaWarpGate(other).enabled);
			}

			OpticalGateInputs og{};
			og.warpActive = og.extendedFormatsEnabled = og.programsValid = true;
			og.maxPushDescriptors = 32u; og.maxPushConstantsSize = 256u; og.deviceId = 0x7550u;
			CHECK(!EvaluateOpticalComposeGate(og).enabled);
			og.allowUntested = true;
			CHECK(EvaluateOpticalComposeGate(og).enabled);
			og.crashLatched = true;
			CHECK(!EvaluateOpticalComposeGate(og).enabled);

			CHECK(!WarpLatchWanted(false, false) && WarpLatchWanted(true, false) && WarpLatchWanted(false, true));
			CHECK(WarpLatchDone(false, false, 0u, 0u, 1u)); // the composition turned itself off
			CHECK(!WarpLatchDone(false, true, 0u, 9u, 599u) && WarpLatchDone(false, true, 0u, 9u, 600u));
			CHECK(!WarpLatchDone(true, true, 599u, 9u, 5000u) && WarpLatchDone(true, true, 600u, 9u, 1u));
			CHECK(!WarpLatchDone(true, false, 0u, 0u, 599u) && WarpLatchDone(true, false, 0u, 0u, 600u)); // model 16
		}
		{
			const auto d = ResolveDeltaWarpGate(base);
			CHECK(d.enabled && std::string_view(d.reason) == "ok");
		}
		{
			auto in = base; in.envOverride = "0";
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "env_off");
		}
		{
			auto in = base; in.iniEnabled = false;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "env_off");
		}
		{
			auto in = base; in.iniEnabled = false; in.envOverride = "1";
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(d.enabled && std::string_view(d.reason) == "ok");
		}
		{
			auto in = base; in.vendorId = 0x10deu;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "not_amd");
		}
		{
			auto in = base; in.driverId = 1u; // AMD proprietary, not RADV
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "not_radv");
		}
		{
			auto in = base; in.apiVersion = (1u << 22) | (2u << 12);
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "api_below_1_3");
		}
		{
			auto in = base; in.maxPushConstantsSize = 128u;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "push_constants_too_small");
		}
		{
			auto in = base; in.storageImageWriteWithoutFormat = false;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "no_write_without_format");
		}
		{
			auto in = base; in.minSubgroupSize = 64u;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "no_subgroup32");
		}
		{
			auto in = base; in.maxSubgroupSize = 16u;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "no_subgroup32");
		}
		{
			auto in = base; in.requiredSubgroupComputeStage = false;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "no_subgroup32");
		}
		{
			auto in = base; in.dotPreferred = false;
			const auto d = ResolveDeltaWarpGate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "dot_not_preferred");
		}

		// 4. UI labels
		CHECK(std::string_view(DeltaWarpUiLabel(true)) == "Warp: rewritten (Delta-FG)");
		CHECK(std::string_view(DeltaWarpUiLabel(false)) == "Warp: Intel");
	}

	// W1b: D3D12 HLSL DeltaWarp (4d0dee8a) manifest, DXBC/RTS0/PSV0 decode, and gate truth table
	{
		using namespace VulkanPolicy;
		CHECK(kDeltaWarpDxilBytes == 42068u);
		CHECK(kDeltaWarpDxilFnv1a64 == 0x650b97d5a03a5927ULL);
		CHECK(kDeltaWarpD3d12MinShaderModel == 0x64u);

		// 1. Real manifest.json + DeltaWarp4d0dee8a.dxil container, digest, RTS0 v1.1 & PSV0 checks
		const std::string mfPath = "../../third_party/delta_fg/manifest.json";
		std::ifstream mfIn(mfPath, std::ios::binary);
		CHECK(mfIn.good());
		if (mfIn.good())
		{
			const std::string mfText((std::istreambuf_iterator<char>(mfIn)), std::istreambuf_iterator<char>());
			DeltaWarpManifest parsed{};
			CHECK(ParseDeltaWarpManifestJson(mfText, parsed));
			CHECK(parsed.valid);
			CHECK(parsed.dxilValid);
			CHECK(parsed.dxilFile == "DeltaWarp4d0dee8a.dxil");
			CHECK(parsed.dxilBytes >= 32u);
			CHECK(!parsed.d3d12WarpVerified); // Must stay false until local WARP compare log is attached

			const std::string dxilPath = std::string("../../third_party/delta_fg/") + parsed.dxilFile;
			std::ifstream dxIn(dxilPath, std::ios::binary);
			CHECK(dxIn.good());
			if (dxIn.good())
			{
				std::vector<uint8_t> dxBytes((std::istreambuf_iterator<char>(dxIn)), std::istreambuf_iterator<char>());
				CHECK(dxBytes.size() == parsed.dxilBytes);
				std::string reason;
				CHECK(ValidateDeltaWarpDxilContainer(dxBytes.data(), dxBytes.size(), &reason));
				CHECK(reason == "ok");

				// Negative: zeroed digest (unsigned DXIL) must fail
				auto unsignedCopy = dxBytes;
				for (size_t i = 4u; i < 20u; ++i) unsignedCopy[i] = 0u;
				CHECK(!ValidateDeltaWarpDxilContainer(unsignedCopy.data(), unsignedCopy.size(), &reason));
				CHECK(reason == "unsigned_digest");

				// Negative: bad magic
				auto badMagic = dxBytes;
				badMagic[0] = 'X';
				CHECK(!ValidateDeltaWarpDxilContainer(badMagic.data(), badMagic.size(), &reason));
				CHECK(reason == "bad_magic");
			}
		}

		// 2. D3D12 gate truth table
		DeltaWarpD3d12GateInput base{};
		base.vendorId = kDeltaWarpVendorAmd;
		base.shaderModelQueryOk = true;
		base.highestShaderModel = kDeltaWarpD3d12MinShaderModel;
		base.waveQueryOk = true;
		base.waveLaneCountMin = 32u;
		base.waveLaneCountMax = 64u;
		base.isXvkDevice = false;
		base.isXmxPort = false;
		base.programLoaded = true;
		base.warpVerified = true;
		base.iniEnabled = true;
		base.envOverride = nullptr;

		{
			const auto d = ResolveDeltaWarpD3d12Gate(base);
			CHECK(d.enabled && std::string_view(d.reason) == "ok");
		}
		{
			auto in = base; in.warpVerified = false;
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(d.enabled && std::string_view(d.reason) == "on_unverified");
		}
		{
			auto in = base; in.iniEnabled = false;
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "off_in_menu");
		}
		{
			auto in = base; in.warpVerified = false; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(d.enabled && std::string_view(d.reason) == "on_unverified");
		}
		{
			auto in = base; in.envOverride = "0";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "env_off");
		}
		{
			auto in = base; in.iniEnabled = false;
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "off_in_menu");
		}
		// XEFG_DELTA_WARP=1 MUST NOT bypass hardware / route gates
		{
			auto in = base; in.isXvkDevice = true; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "vulkan_route");
		}
		{
			auto in = base; in.isXmxPort = true; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "xmx_port");
		}
		{
			auto in = base; in.vendorId = 0x10DEu; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "not_amd");
		}
		{
			auto in = base; in.shaderModelQueryOk = false; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "sm");
		}
		{
			auto in = base; in.highestShaderModel = 0x63u; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "sm");
		}
		{
			auto in = base; in.waveQueryOk = false; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "wave");
		}
		{
			// GCN (64/64) must be rejected even with XEFG_DELTA_WARP=1
			auto in = base; in.waveLaneCountMin = 64u; in.waveLaneCountMax = 64u; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "wave");
		}
		{
			auto in = base; in.programLoaded = false; in.envOverride = "1";
			const auto d = ResolveDeltaWarpD3d12Gate(in);
			CHECK(!d.enabled && std::string_view(d.reason) == "no_program");
		}
	}


	// W1c: OpticalCompose + MotionMap + Quad composition policy tests (Spec r3 + W1c-B §8)
	{
		using namespace VulkanPolicy;

		// 1. OpticalResourceOverlaps: adjacent, partial overlap, different heap, requirements.size > desc.Width
		{
			OpticalResourceDesc a{}; a.handle = 1; a.heap = 100; a.heapOffset = 0; a.memorySize = 4096; a.isBuffer = true;
			OpticalResourceDesc b{}; b.handle = 2; b.heap = 100; b.heapOffset = 4096; b.memorySize = 4096; b.isBuffer = true;
			CHECK(!OpticalResourceOverlaps(a, b)); // adjacent, non-overlapping
			b.heapOffset = 4095;
			CHECK(OpticalResourceOverlaps(a, b));  // 1-byte overlap
			b.heap = 200;
			CHECK(!OpticalResourceOverlaps(a, b)); // different heap
			b.handle = 1;
			CHECK(OpticalResourceOverlaps(a, b));  // same handle always overlaps
			// Buffer where VkMemoryRequirements::size (aligned 65536) exceeds desc.Width (1000)
			OpticalResourceDesc c{}; c.handle = 3; c.heap = 100; c.heapOffset = 0; c.memorySize = 65536; c.isBuffer = true;
			OpticalResourceDesc d{}; d.handle = 4; d.heap = 100; d.heapOffset = 4096; d.memorySize = 4096; d.isBuffer = true;
			CHECK(OpticalResourceOverlaps(c, d));
		}

		// 2. Quad dispatch groups: 1080p must round up to 120 x 68 (not 120 x 67!)
		{
			uint32_t qx = 0, qy = 0;
			const uint32_t gx1080 = (1920u + 7u) / 8u; // 240
			const uint32_t gy1080 = (1080u + 7u) / 8u; // 135
			OpticalComposeQuadGroups(gx1080, gy1080, qx, qy);
			CHECK(qx == 120u && qy == 68u);
			uint32_t mx = 0, my = 0;
			OpticalMotionMapGroups(480u, 270u, mx, my);
			CHECK(mx == ((482u + 15u) / 16u) && my == ((272u + 15u) / 16u));
			CHECK(OpticalComposeQuadAllowed(0u, 0u, 1920u, 1080u));
			CHECK(OpticalComposeQuadAllowed(1u, 0u, 2560u, 1440u));
			CHECK(!OpticalComposeQuadAllowed(2u, 0u, 2560u, 1440u));
			CHECK(!OpticalComposeQuadAllowed(5u, 0u, 2560u, 1440u));
			CHECK(!OpticalComposeQuadAllowed(0u, 1u, 2560u, 1440u));
			CHECK(!OpticalComposeQuadAllowed(0u, 0u, 1921u, 1080u));
			// Mode 4 isn't one for the quads, only for Sharper motion's version that adds the interface
			CHECK(!OpticalComposeQuadAllowed(4u, 0u, 2560u, 1440u) && OpticalComposeAddsInterface(4u, 0u, 2560u, 1440u));
			// Sharper motion: not with AMD's Windows driver (1) unless it's to be looked at. RADV (3), NVIDIA (4) and the tests' (13) have it
			CHECK(!SharperMotionIsRight(1u, false) && SharperMotionIsRight(1u, true) && SharperMotionIsRight(3u, false) && SharperMotionIsRight(4u, false) && SharperMotionIsRight(13u, false));
			CHECK(!OpticalComposeAddsInterface(0u, 0u, 2560u, 1440u) && !OpticalComposeAddsInterface(5u, 0u, 2560u, 1440u));
			CHECK(!OpticalComposeAddsInterface(4u, 1u, 2560u, 1440u) && !OpticalComposeAddsInterface(4u, 0u, 2560u, 1441u));
		}

		// 3. Push constant packers: 32, 40, 48 words (explicitly verifying words 24, 25, 27)
		{
			uint32_t w[51]{};
			w[0] = 10u; w[1] = 20u; w[2] = 2560u; w[3] = 1440u;
			w[4] = 30u; w[5] = 40u; w[6] = 2560u; w[7] = 1440u;
			w[8] = 2560u; w[9] = 1440u;
			w[10] = OpticalFloatToUintBits(1.0f / 2560.0f); w[11] = OpticalFloatToUintBits(1.0f / 1440.0f);
			w[12] = 640u; w[13] = 360u;
			w[20] = OpticalFloatToUintBits(1.0f); w[21] = OpticalFloatToUintBits(1.0f);
			w[22] = OpticalFloatToUintBits(0.1f); w[23] = OpticalFloatToUintBits(-0.1f);
			w[26] = OpticalFloatToUintBits(2560.0f); w[27] = OpticalFloatToUintBits(1440.0f);
			w[28] = 1280u; w[29] = 720u; w[30] = 1280u; w[31] = 720u;
			w[32] = 2u; w[33] = 3u;
			w[36] = 640u; w[37] = 360u; w[38] = 2560u; w[39] = 1440u;
			w[42] = OpticalFloatToUintBits(1.0f / 2560.0f); w[43] = OpticalFloatToUintBits(1.0f / 1440.0f);
			w[44] = OpticalFloatToUintBits(1.0f / 2560.0f); w[45] = OpticalFloatToUintBits(1.0f / 1440.0f);
			w[46] = 640u; w[47] = OpticalFloatToUintBits(4.0f); w[48] = 0u; w[50] = OpticalFloatToUintBits(0.5f);

			uint32_t c[18]{};
			for (uint32_t i = 0; i < 18u; ++i) c[i] = 100u + i;

			uint32_t p32[32]{};
			PackMapWarpConstants(w, p32);
			CHECK(p32[0] == 1280u && p32[1] == 720u && p32[2] == 1280u && p32[3] == 720u);
			CHECK(p32[8] == OpticalFloatToUintBits(2559.0f));
			CHECK(p32[9] == OpticalFloatToUintBits(1439.0f));
			CHECK(p32[11] == OpticalFloatToUintBits(0.5f));
			CHECK(p32[12] == 639u && p32[13] == 359u && p32[14] == 640u && p32[15] == 0u);
			CHECK(p32[28] == 2u && p32[29] == 3u && p32[30] == 640u && p32[31] == 360u);

			uint32_t p40[40]{};
			PackOpticalComposeConstants(c, w, p40);
			CHECK(p40[0] == 100u && p40[17] == 117u && p40[18] == 0u && p40[19] == 0u);
			// Non-MAP: word 24,25 = rectB.xy = w[4], w[5] (NOT flowStep!)
			CHECK(p40[24] == 30u && p40[25] == 40u && p40[26] == 2560u && p40[27] == 1440u);
			CHECK(p40[38] == 640u && p40[39] == w[47]);
			// Words 28..39 are w[36..47] as they are. All different, so that frame A's inverse size (34, 35) can't be frame B's (36, 37)
			for (uint32_t i = 36u; i < 48u; ++i) w[i] = 9000u + i;
			PackOpticalComposeConstants(c, w, p40);
			for (uint32_t i = 0; i < 12u; ++i) CHECK(p40[28u + i] == 9036u + i);
			w[36] = 640u; w[37] = 360u; w[38] = 2560u; w[39] = 1440u; w[40] = w[41] = 0u;
			w[42] = OpticalFloatToUintBits(1.0f / 2560.0f); w[43] = OpticalFloatToUintBits(1.0f / 1440.0f);
			w[44] = w[42]; w[45] = w[43]; w[46] = 640u; w[47] = OpticalFloatToUintBits(4.0f);

			uint32_t p48[48]{};
			PackOpticalComposeMapConstants(c, w, p48);
			CHECK(p48[0] == 100u && p48[17] == 117u && p48[18] == 0u && p48[19] == 0u);
			// MAP: word 24,25 = float(W-1), float(H-1); word 27 = t (w[50])
			CHECK(p48[24] == OpticalFloatToUintBits(2559.0f));
			CHECK(p48[25] == OpticalFloatToUintBits(1439.0f));
			CHECK(p48[26] == w[47]);
			CHECK(p48[27] == OpticalFloatToUintBits(0.5f));
			CHECK(p48[28] == 639u && p48[29] == 359u && p48[30] == 640u);
		}

		// 4. CheckOpticalWarp: pass for all 4 allowed resolutions + fail cases
		auto makeRes = [](uint64_t h, uint32_t W, uint32_t H, bool buf = false) {
			OpticalResourceDesc r{};
			r.handle = h; r.heap = 1000u + h; r.heapOffset = 0; r.memorySize = buf ? 16ull * 1024ull * 1024ull : 4ull * W * H;
			r.width = W; r.height = H; r.vkFormat = kOpticalVkFormatRgb10A2;
			r.viewType2d = !buf; r.baseMip = 0; r.baseLayer = 0; r.defaultSwizzle = true; r.external = false; r.isBuffer = buf;
			return r;
		};
		auto makeWarpCase = [&](uint32_t W, uint32_t H, uint32_t w[51], OpticalWarpInputs& wi) {
			std::memset(w, 0, sizeof(uint32_t) * 51u);
			const uint32_t fW = W / 4u, fH = H / 4u, mW = W / 4u, mH = H / 4u;
			w[2] = W; w[3] = H; w[6] = W; w[7] = H; w[8] = W; w[9] = H;
			w[10] = OpticalFloatToUintBits(1.0f / float(W)); w[11] = OpticalFloatToUintBits(1.0f / float(H));
			w[12] = mW; w[13] = mH; w[16] = mW; w[17] = mH;
			w[20] = OpticalFloatToUintBits(1.0f); w[21] = OpticalFloatToUintBits(1.0f);
			w[22] = OpticalFloatToUintBits(0.1f); w[23] = OpticalFloatToUintBits(-0.1f);
			w[26] = OpticalFloatToUintBits(float(W)); w[27] = OpticalFloatToUintBits(float(H));
			w[28] = W / 2u; w[29] = H / 2u; w[30] = W / 2u; w[31] = H / 2u;
			w[36] = fW; w[37] = fH; w[38] = W; w[39] = H;
			w[42] = OpticalFloatToUintBits(1.0f / float(W)); w[43] = OpticalFloatToUintBits(1.0f / float(H));
			w[44] = OpticalFloatToUintBits(1.0f / float(W)); w[45] = OpticalFloatToUintBits(1.0f / float(H));
			w[46] = fW; w[47] = OpticalFloatToUintBits(4.0f); w[50] = OpticalFloatToUintBits(0.5f);

			wi = {};
			wi.x = (w[28] + 7u) / 8u; wi.y = (w[29] + 15u) / 16u; wi.z = 1u;
			wi.w = w; wi.pushWords = 51u;
			wi.flow = makeRes(1, W, H, true);
			wi.frameA = makeRes(2, W, H);
			wi.frameB = makeRes(3, W, H);
			wi.u0 = makeRes(4, W / 2u, H / 2u);
			for (int i = 0; i < 4; ++i) wi.u[i] = makeRes(10 + i, W, H);
		};
		const std::pair<uint32_t, uint32_t> allowedRes[4] = {{1920,1080},{2560,1440},{3440,1440},{3840,2160}};
		for (const auto& [rw, rh] : allowedRes)
		{
			uint32_t w[51]{}; OpticalWarpInputs wi{};
			makeWarpCase(rw, rh, w, wi);
			CHECK(CheckOpticalWarp(wi).ok);
		}
		{
			uint32_t w[51]{}; OpticalWarpInputs wi{};
			makeWarpCase(2560u, 1440u, w, wi);
			{ auto t = wi; t.pushWords = 50u; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.z = 2u; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.x -= 1u; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.frameA.vkFormat = 37u; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.u[2].external = true; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.u[1].handle = t.u[0].handle; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.u[0].heap = t.frameA.heap; t.u[0].heapOffset = 0; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.flow.memorySize = 100u; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.u0.heap = t.flow.heap; CHECK(!CheckOpticalWarp(t).ok); }
			{ auto t = wi; t.frameB.defaultSwizzle = false; CHECK(!CheckOpticalWarp(t).ok); }
			{ uint32_t w2[51]{}; OpticalWarpInputs t{}; makeWarpCase(1280u, 720u, w2, t); CHECK(!CheckOpticalWarp(t).ok); }
		}

		// 5. CheckMotionMap pass + fail cases
		{
			uint32_t w[51]{}; OpticalWarpInputs wi{};
			makeWarpCase(2560u, 1440u, w, wi);
			OpticalMotionMapInputs mi{};
			mi.w = w; mi.pushWords = 51u; mi.pipelinesReady = true; mi.mapImagesReady = true;
			mi.motion = makeRes(20, 640, 360);
			mi.depth  = makeRes(21, 640, 360);
			mi.noise  = makeRes(22, 32, 32);
			mi.proj   = makeRes(23, 640, 360, true);
			CHECK(CheckMotionMap(mi).ok);
			{ auto t = mi; t.pipelinesReady = false; CHECK(!CheckMotionMap(t).ok); }
			{ auto t = mi; t.mapImagesReady = false; CHECK(!CheckMotionMap(t).ok); }
			{ uint32_t w2[51]; std::memcpy(w2, w, sizeof(w2)); w2[22] = OpticalFloatToUintBits(1.0f); auto t = mi; t.w = w2; CHECK(!CheckMotionMap(t).ok); }
			{ uint32_t w2[51]; std::memcpy(w2, w, sizeof(w2)); w2[50] = OpticalFloatToUintBits(1.0f); auto t = mi; t.w = w2; CHECK(!CheckMotionMap(t).ok); }
			{ uint32_t w2[51]; std::memcpy(w2, w, sizeof(w2)); w2[0] = 4u; auto t = mi; t.w = w2; CHECK(!CheckMotionMap(t).ok); }
			{ uint32_t w2[51]; std::memcpy(w2, w, sizeof(w2)); w2[42] = OpticalFloatToUintBits(0.5f); auto t = mi; t.w = w2; CHECK(!CheckMotionMap(t).ok); }
		}

		// 6. CheckOpticalComposition pass + fail cases
		{
			uint32_t c[18]{}; c[12] = 2560u; c[13] = 1440u;
			OpticalComposeInputs ci{};
			ci.x = 320u; ci.y = 180u; ci.z = 1u;
			ci.c = c; ci.pushWords = 18u; ci.warpW = 2560u; ci.warpH = 1440u;
			for (int i = 0; i < 4; ++i) { ci.warpU[i] = makeRes(10 + i, 2560, 1440); ci.compT[i] = ci.warpU[i]; }
			ci.t0WrittenInWindow = true;
			ci.outU0 = makeRes(30, 2560, 1440);
			ci.flow = makeRes(1, 2560, 1440, true);
			ci.frameA = makeRes(2, 2560, 1440);
			ci.frameB = makeRes(3, 2560, 1440);
			ci.motion = makeRes(20, 640, 360);
			ci.noise = makeRes(22, 32, 32);
			ci.map0 = makeRes(24, 642, 362);
			ci.map1 = makeRes(25, 642, 362);
			ci.useMap = true;
			CHECK(CheckOpticalComposition(ci).ok);
			{ auto t = ci; t.t0WrittenInWindow = false; CHECK(!CheckOpticalComposition(t).ok); }
			{ auto t = ci; t.x = 319u; CHECK(!CheckOpticalComposition(t).ok); }
			{ auto t = ci; t.compT[2].handle = 999u; CHECK(!CheckOpticalComposition(t).ok); }
			{ auto t = ci; t.outU0.vkFormat = 37u; CHECK(!CheckOpticalComposition(t).ok); }
			{ auto t = ci; t.outU0.heap = t.frameA.heap; CHECK(!CheckOpticalComposition(t).ok); }
			{ auto t = ci; t.outU0.heap = t.map0.heap; CHECK(!CheckOpticalComposition(t).ok); }
			{ auto t = ci; t.otherBindingsValid = false; CHECK(!CheckOpticalComposition(t).ok); }
		}

		// 6b. The rest of XeFG's warps, on Vulkan: 8-bit outputs, depth that isn't reversed, motion vectors of the output's size, any size
		{
			uint32_t w[51]{}; OpticalWarpInputs wi{};
			makeWarpCase(1366u, 769u, w, wi);
			w[28] = 683u; w[29] = 385u; w[30] = 683u; w[31] = 385u;
			wi.x = 86u; wi.y = 25u;
			CHECK(std::string_view(CheckOpticalWarp(wi).reason) == "odd_size");
			wi.anySize = true;
			CHECK(CheckOpticalWarp(wi).ok);
			{ uint32_t w2[51]; std::memcpy(w2, w, sizeof(w2)); w2[29] = 384u; auto t = wi; t.w = w2; CHECK(std::string_view(CheckOpticalWarp(t).reason) == "half_size"); }
			{ auto t = wi; t.packed = true; CHECK(std::string_view(CheckOpticalWarp(t).reason) == "frame_format"); }
			for (const uint32_t format : {kOpticalVkFormatRgba8, kOpticalVkFormatBgra8})
			{
				auto t = wi;
				t.packed = true;
				t.frameA.vkFormat = t.frameB.vkFormat = format;
				for (auto& u : t.u) u.vkFormat = format;
				t.u[3] = {}; // XeFG's warp for these has three
				CHECK(CheckOpticalWarp(t).ok);
				{ auto b = t; b.packed = false; CHECK(!CheckOpticalWarp(b).ok); }
				{ auto b = t; b.u[2] = {}; CHECK(!CheckOpticalWarp(b).ok); }
				OpticalComposeInputs c{};
				uint32_t cw[18]{}; cw[12] = 1366u; cw[13] = 769u;
				c.x = 171u; c.y = 97u; c.z = 1u; c.c = cw; c.pushWords = 18u; c.warpW = 1366u; c.warpH = 769u;
				for (int i = 0; i < 3; ++i) c.warpU[i] = c.compT[i] = t.u[i];
				c.t0WrittenInWindow = true;
				c.outU0 = makeRes(30, 1366, 769);
				c.outU0.vkFormat = format;
				CHECK(!CheckOpticalComposition(c).ok);
				c.packed = true;
				CHECK(CheckOpticalComposition(c).ok);
			}
			CHECK(OpticalComposeQuadAllowed(0u, 0u, 1366u, 769u, true) && !OpticalComposeQuadAllowed(4u, 0u, 1366u, 769u, true));
			CHECK(OpticalComposeAddsInterface(4u, 0u, 1366u, 769u, true) && !OpticalComposeAddsInterface(4u, 1u, 1366u, 769u, true));

			// Motion vectors of the output's size: a cell is a pixel, there's no depth, and whatever the jitter is, it isn't asked
			OpticalMotionMapInputs mi{};
			uint32_t full[51], words[51];
			std::memcpy(full, w, sizeof(full));
			full[12] = full[16] = 1366u; full[13] = full[17] = 769u;
			full[18] = OpticalFloatToUintBits(1.0f / 1366.0f); full[19] = OpticalFloatToUintBits(1.0f / 769.0f);
			full[22] = OpticalFloatToUintBits(1.5f); full[23] = OpticalFloatToUintBits(-0.25f);
			OpticalWarpWords(full, true, words);
			CHECK(words[22] == 0u && words[23] == 0u && std::memcmp(words, full, 22u * 4u) == 0 && std::memcmp(words + 24, full + 24, 27u * 4u) == 0);
			mi.w = words; mi.pushWords = 51u; mi.pipelinesReady = true; mi.mapImagesReady = true;
			mi.motion = makeRes(20, 1366, 769);
			mi.noise = makeRes(22, 32, 32);
			mi.proj = makeRes(23, 1366, 769, true);
			CHECK(std::string_view(CheckMotionMap(mi).reason) == "missing_map_binding");
			mi.fullMotion = true;
			CHECK(CheckMotionMap(mi).ok);
			{ uint32_t w2[51]; std::memcpy(w2, words, sizeof(w2)); w2[18] = 0u; auto t = mi; t.w = w2; CHECK(!CheckMotionMap(t).ok); w2[49] = 1u; CHECK(CheckMotionMap(t).ok); }
			{ uint32_t w2[51]; std::memcpy(w2, words, sizeof(w2)); w2[17] = 768u; auto t = mi; t.w = w2; CHECK(!CheckMotionMap(t).ok); }
			OpticalWarpWords(full, false, words);
			CHECK(std::memcmp(words, full, sizeof(words)) == 0);
			uint32_t push[48]{};
			SetSharpSplat(full, true, push);
			SetSharpJitter(full, push);
			CHECK(push[16] == full[22] && push[17] == full[23] && push[18] == 1367u && push[19] == 769u);
		}

		// 6b2. XeFG's model 16: the last constants of its warp are in another order, and its flow is worked out once, in cells
		{
			const auto word = [](uint32_t v) { return OpticalUintBitsToFloat(v); };
			uint32_t w[51]{}, own[51]; OpticalWarpInputs wi{};
			makeWarpCase(1920u, 1080u, w, wi);
			std::memcpy(own, w, sizeof(own));
			own[46] = 512u;
			own[47] = 1u;                                  // HDR
			own[48] = 0u;
			own[49] = OpticalFloatToUintBits(0.25f);       // the time
			own[50] = OpticalFloatToUintBits(4.0f);        // the flow's scale
			OpticalWarpWords(own, false, w, true);
			CHECK(std::memcmp(w, own, 47u * 4u) == 0 && word(w[47]) == 4.0f && w[48] == 1u && w[49] == 0u && word(w[50]) == 0.25f);
			wi.w = w;
			CHECK(CheckOpticalWarp(wi).ok);
			uint32_t flow[kFlowMapWords]{};
			PackFlowMapConstants(w, flow);
			CHECK(flow[0] == 480u && flow[1] == 270u && flow[2] == 512u && flow[3] == 0u);
			CHECK(word(flow[4]) == 0.25f && word(flow[5]) == 0.25f); // a quarter of a cell in a pixel, times 4, at a quarter of the time
			uint32_t gx = 0u, gy = 0u;
			FlowMapGroups(481u, 270u, gx, gy);
			CHECK(gx == 61u && gy == 34u && FlowMapBytes(480u, 270u) == 480ull * 270ull * 8ull);
			CHECK(!FlowMapGridAllowed(1u, 270u) && !FlowMapGridAllowed(480u, 1u) && FlowMapGridAllowed(2u, 2u));
			// Whoever reads that flow: the frame's size, the last cell, no padding, and the time where the others have it
			const auto reads = [&](const uint32_t* step, const uint32_t* last) {
				return word(step[0]) == 1920.0f && word(step[1]) == 1080.0f && last[0] == 479u && last[1] == 269u && last[2] == 480u;
			};
			uint32_t push[48]{}, c[18]{};
			PackMapWarpConstants(w, push);
			CHECK(word(push[8]) == 1919.0f && push[14] == 512u);
			PackFlowMapReader(w, push + 8, push + 12);
			CHECK(reads(push + 8, push + 12) && word(push[11]) == 0.25f);
			PackOpticalComposeMapConstants(c, w, push);
			PackFlowMapReader(w, push + 24, push + 28);
			CHECK(reads(push + 24, push + 28) && word(push[27]) == 0.25f);
			PackDeltaCompositionConstants(c, w, push);
			PackFlowMapReader(w, push + 24, push + 28);
			CHECK(reads(push + 24, push + 28) && word(push[27]) == 0.25f / 0.75f);
			// What Sharper motion and Cleaner UI have of their own for it, and what they don't
			uint32_t ofModel16 = 0u;
			for (uint32_t i = 0u; i < kSharpHudShaders; ++i)
			{
				const uint32_t s = Model16ShaderFor(i);
				CHECK(s == kModel16Shaders || !ReadsColumns(i));
				if (s == kModel16Shaders) continue;
				++ofModel16;
				std::string name = kModel16ShaderNames[s];
				name.erase(name.find("16"), 2u);
				CHECK(name == kSharpHudShaderNames[i]);
			}
			CHECK(ofModel16 == 16u);
		}

		// 6c. Which of XeFG's programs each mode is, and which of them a context asks for
		{
			uint32_t warps = 0u, compositions = 0u, base = 0u;
			for (const auto& m : kOpticalModes)
			{
				CHECK(FindOpticalMode(m.dxilSha256) == &m);
				(m.composition ? compositions : warps) += 1u;
				base += m.Base() ? 1u : 0u;
				CHECK(!m.composition || (!m.normal && !m.full));
				// The rewritten warps say the same of theirs
				if (const auto* v = FindDeltaWarpVariantBySha256(m.dxilSha256))
					CHECK(v->program == m.program && v->model == (m.model16 ? 16u : 18u) && v->packed == m.packed && v->holeMinus == m.normal);
				CHECK(!m.model16 || (!m.composition && !m.full));
				CHECK(OpticalModeExpected(m, 0u, -1));
				CHECK(OpticalModeExpected(m, 0u, -1, 16) == (m.composition || m.model16) && OpticalModeExpected(m, 0u, -1, 18) == !m.model16);
				CHECK(OpticalModeExpected(m, 8u, -1) == m.packed && OpticalModeExpected(m, 10u, -1) == !m.packed);
			}
			CHECK(warps == 10u && compositions == 2u && base == 2u);
			CHECK(FindOpticalMode(kDeltaWarpDxilSha256)->Base() && FindOpticalMode(kOpticalComposeDxilSha256)->Base() && FindOpticalMode("00") == nullptr);
			// An 8-bit output and depth that isn't reversed: its own warp, the one for motion vectors of the output's size, and the composition.
			// Model 16's has no warp for motion vectors of the output's size
			for (const uint32_t bits : {8u, 10u})
				for (const int32_t inverted : {0, 1})
				{
					uint32_t asked = 0u, model18 = 0u, model16 = 0u;
					for (const auto& m : kOpticalModes)
					{
						asked += OpticalModeExpected(m, bits, inverted) ? 1u : 0u;
						model18 += OpticalModeExpected(m, bits, inverted, 18) ? 1u : 0u;
						model16 += OpticalModeExpected(m, bits, inverted, 16) ? 1u : 0u;
					}
					CHECK(asked == 4u && model18 == 3u && model16 == 2u);
				}
			CHECK(OpticalOutputBits(24u) == 10u && OpticalOutputBits(28u) == 8u && OpticalOutputBits(87u) == 8u && OpticalOutputBits(10u) == 0u);
		}

		// 6d. The same kernel for an output of any format
		{
			// A capability, the images of the output, of 10 bits, and of another format, and an instruction to keep
			const std::vector<uint32_t> code = {0x07230203u, 0x00010600u, 0u, 90u, 0u, 2u << 16u | 17u, 1u,
				9u << 16u | 25u, 10u, 6u, 1u, 0u, 0u, 0u, 2u, 11u, 9u << 16u | 25u, 12u, 6u, 1u, 0u, 0u, 0u, 2u, 30u, 1u << 16u | 253u};
			const auto any = OpticalAnyFormat(code);
			CHECK(any.size() == code.size() + 2u && any[5] == (2u << 16u | 17u) && any[6] == 56u && any[17] == 0u && any[26] == 30u);
			CHECK(std::equal(code.begin(), code.begin() + 5, any.begin()) && any.back() == code.back());
			CHECK(OpticalAnyFormat(any) == any); // it has the capability once
			auto cut = code;
			cut.back() = 3u << 16u | 253u; // longer than what's left
			CHECK(OpticalAnyFormat(cut) == cut);
		}

		// 7. Gate truth table (W1c-B §6): exact order; env=1 ONLY bypasses unverified_gpu
		{
			OpticalGateInputs base{};
			base.envOverride = -1;
			base.iniEnabled = true;
			base.warpActive = true;
			base.crashLatched = false;
			base.extendedFormatsEnabled = true;
			base.maxPushDescriptors = 32u;
			base.maxPushConstantsSize = 256u;
			base.programsValid = true;
			base.deviceId = kOpticalNavi22DeviceId;
			base.gpuVerified = false;
			{
				const auto d = EvaluateOpticalComposeGate(base);
				CHECK(d.enabled && std::string_view(d.reason) == "ok" && !d.gpuVerified);
			}
			{ auto t = base; t.envOverride = 0; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "env_off"); }
			{ auto t = base; t.iniEnabled = false; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "env_off"); }
			{ auto t = base; t.warpActive = false; t.envOverride = 1; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "warp_off"); }
			{ auto t = base; t.crashLatched = true; t.envOverride = 1; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "latched"); }
			{ auto t = base; t.extendedFormatsEnabled = false; t.envOverride = 1; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "no_extended_formats"); }
			{ auto t = base; t.maxPushDescriptors = 16u; t.envOverride = 1; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "push_descriptors"); }
			{ auto t = base; t.programsValid = false; t.envOverride = 1; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "no_program"); }
			{ auto t = base; t.deviceId = 0x73bfu; const auto d = EvaluateOpticalComposeGate(t); CHECK(!d.enabled && std::string_view(d.reason) == "unverified_gpu"); }
			{ auto t = base; t.deviceId = 0x73bfu; t.envOverride = 1; const auto d = EvaluateOpticalComposeGate(t); CHECK(d.enabled && std::string_view(d.reason) == "forced_unverified_gpu"); }
		}

		// 8. OpticalStaleTracker: mark, write-clear, destroy-clear
		{
			OpticalStaleTracker st;
			const uint64_t imgs[4] = {101, 102, 103, 104};
			st.MarkStale(imgs);
			CHECK(st.IsStale(101) && st.IsStale(104) && !st.IsStale(999));
			st.ClearOnWrite(102);
			CHECK(!st.IsStale(102) && st.IsStale(103));
			st.ClearOnDestroy(104);
			CHECK(!st.IsStale(104) && st.Size() == 2u);
			st.ClearAll();
			CHECK(st.Size() == 0u);
		}

		// 9. ParseOpticalManifestJson on real third_party/delta_fg/manifest.json
		{
			std::ifstream ifs("../../third_party/delta_fg/manifest.json");
			if (!ifs) ifs.open("../../third_party/delta_fg/manifest.json");
			CHECK(static_cast<bool>(ifs));
			if (ifs)
			{
				const std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
				OpticalManifestInfo mi{};
				CHECK(ParseOpticalManifestJson(text, mi));
				CHECK(!mi.gpuVerified);
				CHECK(mi.shaders[0].name == "DeltaWarpMotion" && mi.shaders[0].pushConstantBytes == 204u);
				CHECK(mi.shaders[2].name == "DeltaWarpMap" && mi.shaders[2].pushConstantBytes == 128u);
				CHECK(mi.shaders[4].name == "DeltaCompose" && mi.shaders[4].pushConstantBytes == 160u);
				CHECK(mi.shaders[6].name == "DeltaComposeQuads" && mi.shaders[6].pushConstantBytes == 192u);

				// Sharper motion's and Cleaner UI's: the files are the manifest's, and take what it says
				CHECK(mi.hasColumnShaders && mi.hasSharpHudShaders);
				for (uint32_t i = 0; i < kSharpHudShaders; ++i)
				{
					const auto& e = mi.sharpHudShaders[i];
					CHECK(e.name == kSharpHudShaderNames[i] && e.spvFile == e.name + ".spv" && e.pushConstantBytes == 192u);
					std::ifstream sf("../../third_party/delta_fg/" + e.spvFile, std::ios::binary);
					CHECK(static_cast<bool>(sf));
					const std::string bytes((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
					CHECK(bytes.size() == e.bytes && bytes.size() % 4u == 0u);
					std::vector<uint32_t> words(bytes.size() / 4u);
					std::memcpy(words.data(), bytes.data(), words.size() * 4u);
					const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(words.data(), words.size());
					CHECK(iface.valid && iface.hasPushConstant && iface.bindings.size() == e.bindings.size());
					for (size_t b = 0; b < std::min(iface.bindings.size(), e.bindings.size()); ++b)
						CHECK(iface.bindings[b].binding == e.bindings[b]);
					const auto has = [&](uint32_t binding, VulkanDp4aPolicy::DescriptorType type) {
						return std::any_of(iface.bindings.begin(), iface.bindings.end(),
							[&](const auto& b) { return b.binding == binding && b.type == type; });
					};
					// The splat is a buffer that only Sharper motion's read; the output is an image; the lists are a buffer
					CHECK(has(18u, VulkanDp4aPolicy::DescriptorType::StorageBuffer) == (i <= kSharpColumnsHud));
					if (i <= kQuadsReadsMade)
						CHECK(has(64u, VulkanDp4aPolicy::DescriptorType::StorageImage) && has(192u, VulkanDp4aPolicy::DescriptorType::Sampler));
					CHECK(has(32u, VulkanDp4aPolicy::DescriptorType::StorageBuffer) == (i >= kSharpQuadsList && i != kHudMadeRaw)); // which only copies
					// The compositions by the game's pictures without interface read both of them, and the one for an interface that moves how far it went
					if (i == kQuadsBare || i == kQuadsReads || i == kQuadsReadsMade || i == kQuadsSway || i == kQuadsDrawn || i == kHudBare || i == kHudDrawn || i == kSwayFine || i == kQuadsMade || i == kHudBareMade)
						CHECK(has(3u, VulkanDp4aPolicy::DescriptorType::SampledImage) && has(4u, VulkanDp4aPolicy::DescriptorType::SampledImage));
					// Without interface they're as the shown ones
					CHECK(i != kQuadsMarks || (!has(3u, VulkanDp4aPolicy::DescriptorType::SampledImage) &&
						!has(4u, VulkanDp4aPolicy::DescriptorType::SampledImage)));
					CHECK(!IsBareShader(i) || has(13u, VulkanDp4aPolicy::DescriptorType::SampledImage) ==
						(i == kQuadsSway || i == kSwayFine || i == kSwaySpread || i == kHudTilesBare));
				}

				// The ones for XeFG's other warps: with the specialization constants that the mod sets, and the splat for Sharper motion's
				CHECK(mi.hasModeShaders);
				for (uint32_t i = 0; i < kModeShaders; ++i)
				{
					const auto& e = mi.modeShaders[i];
					CHECK(e.name == kModeShaderNames[i] && e.spvFile == e.name + ".spv" && e.pushConstantBytes == (i == kModeMotionMap ? 204u : 192u));
					std::ifstream sf("../../third_party/delta_fg/" + e.spvFile, std::ios::binary);
					const std::string bytes((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
					CHECK(bytes.size() == e.bytes && bytes.size() % 4u == 0u && !bytes.empty());
					std::vector<uint32_t> words(bytes.size() / 4u);
					std::memcpy(words.data(), bytes.data(), words.size() * 4u);
					const auto iface = VulkanDp4aPolicy::InspectSpirvInterface(words.data(), words.size());
					CHECK(iface.valid && iface.hasPushConstant && iface.bindings.size() == e.bindings.size());
					for (size_t b = 0; b < std::min(iface.bindings.size(), e.bindings.size()); ++b)
						CHECK(iface.bindings[b].binding == e.bindings[b]);
					CHECK(std::count(e.bindings.begin(), e.bindings.end(), i == kModeMotionMap ? 8u : 18u) == 1);
					// OpDecorate SpecId and OpTypeImage's format
					const auto count = [](const std::vector<uint32_t>& code, uint32_t op, size_t at, uint32_t value) {
						uint32_t found = 0u;
						for (size_t k = 5u; k < code.size() && (code[k] >> 16u) != 0u; k += code[k] >> 16u)
							found += (code[k] & 0xffffu) == op && (code[k] >> 16u) > at && code[k + at] == value ? 1u : 0u;
						return found;
					};
					CHECK(count(words, 71u, 2u, 1u) == (i == kModeMotionMap ? 3u : 1u));
					if (i != kModeMotionMap)
						CHECK(count(words, 25u, 8u, 11u) == 1u && count(OpticalAnyFormat(words), 25u, 8u, 11u) == 0u);
				}
				CHECK(!NeedsModeShader(kModeMotionMap, true, true));
				for (uint32_t i = kModeSharpFull; i < kModeShaders; ++i)
				{
					CHECK(NeedsModeShader(i, true, true) && !NeedsModeShader(i, false, true) && !NeedsModeShader(i, false, false));
					CHECK(NeedsModeShader(i, true, false) == (i == kModeSharpFull || i == kModeSharpFullHudless));
				}
				{
					std::string gone = text;
					const size_t at = gone.find("\"DeltaSharpFullList\"");
					CHECK(at != std::string::npos);
					gone.replace(at, 20u, "\"DeltaSharpFullGone\"");
					OpticalManifestInfo other{};
					CHECK(ParseOpticalManifestJson(gone, other) && other.hasSharpHudShaders && !other.hasModeShaders);
				}

				// One of them missing: neither, but the rest stays
				std::string without = text;
				const size_t at = without.find("\"DeltaHudGrow\"");
				CHECK(at != std::string::npos);
				without.replace(at, 14u, "\"DeltaHudGone\"");
				CHECK(ParseOpticalManifestJson(without, mi));
				CHECK(mi.hasColumnShaders && !mi.hasSharpHudShaders);
			}
		}

		// 9b. What Sharper motion and Cleaner UI are given
		{
			CHECK(NeedsSharpHudShader(kSharpQuads, true, false) && NeedsSharpHudShader(kSharpColumnsHudless, true, false));
			CHECK(!NeedsSharpHudShader(kSharpQuadsList, true, false) && !NeedsSharpHudShader(kQuadsList, true, false) && !NeedsSharpHudShader(kHudTiles, true, false));
			CHECK(!NeedsSharpHudShader(kSharpQuads, false, true) && !NeedsSharpHudShader(kSharpColumnsHud, false, true));
			CHECK(NeedsSharpHudShader(kQuadsList, false, true) && NeedsSharpHudShader(kHudMask, false, true) && NeedsSharpHudShader(kHudTiles, false, true));
			for (uint32_t i = 0; i < kSharpHudShaders; ++i)
				CHECK(NeedsSharpHudShader(i, true, true) && !NeedsSharpHudShader(i, false, false));

			uint32_t c[18]{}, w[51]{}, map[48]{}, delta[48]{};
			for (uint32_t i = 0; i < 18u; ++i) c[i] = 100u + i;
			for (uint32_t i = 0; i < 51u; ++i) w[i] = 9000u + i;
			w[16] = 960u; w[17] = 540u;
			w[36] = 640u; w[37] = 360u; w[38] = 2560u; w[39] = 1440u;
			w[47] = OpticalFloatToUintBits(4.0f); w[50] = OpticalFloatToUintBits(0.25f);
			PackOpticalComposeMapConstants(c, w, map);
			PackDeltaCompositionConstants(c, w, delta);
			// The composition's own but for the divisions: DeltaMap.h's step is (flow - 1) / (size - 1), and t's way to the other frame
			for (uint32_t i = 0; i < 48u; ++i)
				if (i != 24u && i != 25u && i != 27u) CHECK(delta[i] == map[i]);
			CHECK(OpticalUintBitsToFloat(delta[24]) == 639.0f / 2559.0f && OpticalUintBitsToFloat(delta[25]) == 359.0f / 1439.0f);
			CHECK(OpticalUintBitsToFloat(delta[27]) == 0.25f / 0.75f);
			SetSharpSplat(w, false, delta);
			CHECK(delta[18] == 960u && delta[19] == 540u && SharpSplatBytes(w, false) == 960u * 540u * 8u);
			SetSharpSplat(w, true, delta);
			CHECK(delta[18] == 961u && delta[19] == 540u && SharpSplatBytes(w, true) == 961u * 540u * 8u);

			// A stamp is never 0, which is what the images are cleared to, and says in bit 8 whether there is a pair before
			for (uint32_t pair = 0; pair < 600u; ++pair)
			{
				const uint32_t stamp = DeltaHudStamp(pair, false);
				CHECK(stamp >= 1u && stamp <= 255u && DeltaHudStamp(pair, true) == stamp + 256u);
				CHECK(stamp != DeltaHudStamp(pair + 1u, false));
			}

			// The lists: seven starts of 16 bytes, seven lists of a tile each, a stamp for each tile
			CHECK(DeltaHudListAt(kHudListPlain) == 0u && DeltaHudListAt(kHudListTrial) == 48u && DeltaHudListAt(kHudListMarks) == 80u && DeltaHudListAt(kHudListReads) == 96u);
			CHECK(kHudListStart[0] == 64u && kHudListStart[1] == 0u && kHudListStart[2] == 1u && kHudListStart[3] == 0u);
			CHECK(DeltaHudGroups(2560u, 16u) == 160u && DeltaHudGroups(1080u, 16u) == 68u);
			CHECK(DeltaHudListsBytes(2560u, 1440u) >= 112u + (160u * 90u * 7u + 160u * 90u) * 4u);
			CHECK(DeltaHudListsBytes(1920u, 1080u) % 4u == 0u && DeltaHudListsBytes(1920u, 1080u) < 1u << 22u);
			CHECK(OpticalComposeOwnInterface(4u) && !OpticalComposeOwnInterface(0u) && !OpticalComposeOwnInterface(1u) && !OpticalComposeOwnInterface(6u));
			// What is counted about the game's picture without interface, where DeltaHudLists.glsl has it: tileAt(ListsAll + 1, 2 * tilesOf().x)
			CHECK(DeltaHudCountsAt(2560u, 1440u) == (28u + 160u * 90u * 8u + 2u * 160u) * 4u);
			// And a word, three colors and six numbers for each tile (meanAt and throughAt there), the stamps of what is interface for sure,
			// and for each tile what the game draws in both of its pictures, with two counts of them (drawnAt and drawnCountAt)
			CHECK(DeltaHudListsBytes(2560u, 1440u) == DeltaHudCountsAt(2560u, 1440u) + (13u + 2u + 160u * 90u * 93u + 40u * 23u + 11u) * 4u);
			// Of the pictures that are made here, up to those counts: 4.5 MB less at 1440p
			CHECK(DeltaHudListsBytes(2560u, 1440u, false) == DeltaHudCountsAt(2560u, 1440u) + (13u + 2u + 160u * 90u * 10u + 40u * 23u + 6u) * 4u);
			uint32_t bare = 0u, made = 0u, instead = 0u;
			for (uint32_t i = 0u; i < kSharpHudShaders; ++i)
			{
				const std::string_view name = kSharpHudShaderNames[i];
				bare += IsBareShader(i) ? 1u : 0u;
				made += IsMadeShader(i) ? 1u : 0u;
				instead += InsteadOfMade(i) ? 1u : 0u;
				CHECK(IsMadeShader(i) == (name.find("Made") != name.npos) && !(IsMadeShader(i) && (IsBareShader(i) || InsteadOfMade(i))));
				CHECK(IsBareShader(i) == (!IsMadeShader(i) && (name.find("Bare") != name.npos || name.find("Sway") != name.npos ||
					name.find("Drawn") != name.npos || name.find("Marks") != name.npos || name.find("Reads") != name.npos)));
			}
			CHECK(bare == 11u && made == 6u && instead == 5u);
		}

		// 10. UI label
		CHECK(std::string_view(OpticalComposeUiLabel(true, true)) == "Warp: rewritten, not stored (Delta-FG)");
		CHECK(std::string_view(OpticalComposeUiLabel(false, true)) == "Warp: rewritten (Delta-FG)");
		CHECK(std::string_view(OpticalComposeUiLabel(false, false)) == "Warp: Intel");
	}

	// P1-C (W2): FastNetworks gate + fast_table manifest parsing
	{
		using namespace VulkanDp4aPolicy;
		FastNetworksGateInput base{};
		base.iniEnabled = true;
		base.isRdna2 = true;
		base.waveSize = 32u;
		base.hasFastPayload = true;

		auto d = ResolveFastNetworksGate(base);
		CHECK(d.enabled && std::string_view(d.reason) == "on");

		{ auto g = base; g.iniEnabled = false; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "off_in_menu"); }
		{ auto g = base; g.envSet = true; g.envValue = false; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "env_off"); }
		{ auto g = base; g.iniEnabled = false; g.envSet = true; g.envValue = true; d = ResolveFastNetworksGate(g); CHECK(d.enabled && std::string_view(d.reason) == "on"); }
		{ auto g = base; g.isRdna2 = false; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "not_rdna2"); }
		{ auto g = base; g.waveSize = 64u; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "not_wave32"); }
		{ auto g = base; g.isRdna2 = false; g.isRdna3 = true; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "no_wave64"); }
		{ auto g = base; g.isRdna2 = false; g.isRdna3 = g.takesWave64 = true; d = ResolveFastNetworksGate(g); CHECK(d.enabled && std::string_view(d.reason) == "on"); }
		{ auto g = base; g.isRdna2 = false; g.isRdna3 = g.takesWave64 = true; g.waveSize = 64u; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "not_wave32"); }
		// Any other card, for which the clock decides: only its waves matter
		{ auto g = base; g.isRdna2 = false; g.others = true; d = ResolveFastNetworksGate(g); CHECK(d.enabled && std::string_view(d.reason) == "on"); }
		{ auto g = base; g.isRdna2 = false; g.others = true; g.waveSize = 64u; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "not_wave32"); }
		{ auto g = base; g.isRdna2 = false; g.others = true; g.hasFastPayload = false; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "no_payload"); }
		{ auto g = base; g.isRdna2 = false; g.others = g.llpcKernels = true; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "amd_driver_has_its_own"); }
		{ auto g = base; g.hasFastPayload = false; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "no_payload"); }
		{ auto g = base; g.pipelineFailed = true; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "pipeline_failed"); }

		// Synthetic manifest with and without fast_table, and with an unknown variant
		const std::string sha(64u, 'a');
		auto makeConv = [&](const char* v, const char* layer) {
			return std::string("{\"variant\":\"") + v + "\",\"layer\":\"" + layer +
				"\",\"OC\":8,\"PX\":1,\"LANES\":32,\"WAVES\":2,\"KSPLIT\":1}";
		};
		auto makeConvLayer = [&](const char* layer) {
			return "[" + makeConv("BaseV", layer) + "," + makeConv("BaseV", layer) + "," + makeConv("BaseV", layer) + "]";
		};
		const std::string convWave = "[" + makeConvLayer("Stride2In112") + "," + makeConvLayer("In224") + "," +
			makeConvLayer("Stride2In32") + "," + makeConvLayer("In64") + "]";
		const std::string convTbl = "[" + convWave + "," + convWave + "]";
		const std::string oneUnet = "{\"variant\":\"BaseV\",\"OC\":8,\"PX\":1,\"LANES\":32,\"WAVES\":2,\"OSPLIT\":1,\"BSPLIT\":1,\"TW\":0,\"patch\":false,\"fused\":false}";
		std::string unetSize = "[";
		for (int i = 0; i < 12; ++i) { if (i) unetSize += ","; unetSize += oneUnet; }
		unetSize += "]";
		const std::string unetWave = "[" + unetSize + "," + unetSize + "," + unetSize + "]";
		const std::string unetTbl = "[" + unetWave + "," + unetWave + "]";

		auto makeJson = [&](const std::string& extraVariants, const std::string& fastSection) {
			return std::string("{\"schema_version\":1,\"root_signatures\":[{\"file\":\"r.rs\",\"sha256\":\"") + sha +
				"\",\"bytes\":64}],\"spv_files\":{\"b.spv\":{\"sha256\":\"" + sha +
				"\",\"bytes\":64,\"lanes\":32,\"rs_file\":\"r.rs\"}},\"variants\":{\"BaseV\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}" +
				extraVariants + "},\"non_conv\":[{\"name\":\"N\",\"file\":\"b.spv\",\"dxil_sha256\":\"" + sha +
				"\",\"spv_sha256\":\"" + sha + "\",\"bytes\":64}],\"conv_table\":" + convTbl +
				",\"unet_table\":" + unetTbl + fastSection + "}";
		};
		const std::string fastVars =
			",\"DeltaCoarseStride2\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}"
			",\"DeltaRefineConv\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}"
			",\"DeltaRefineStride2\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}"
			",\"DeltaUNetLayer7\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}"
			",\"DeltaUNetLayer9\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}"
			",\"DeltaUNetLayer11\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}";
		const std::string fastSec =
			",\"fast_table\":{\"lanes\":32,\"size\":\"Medium\",\"conv\":["
			"{\"variant\":\"DeltaCoarseStride2\",\"layer_name\":\"Stride2In112\",\"OC\":32,\"PX\":1,\"LANES\":32,\"WAVES\":6,\"KSPLIT\":3},"
			"{\"variant\":\"DeltaRefineConv\",\"layer_name\":\"In64\",\"OC\":16,\"PX\":1,\"LANES\":32,\"WAVES\":8,\"KSPLIT\":4},"
			"{\"variant\":\"DeltaRefineStride2\",\"layer_name\":\"Stride2In32\",\"OC\":32,\"PX\":1,\"LANES\":32,\"WAVES\":1,\"KSPLIT\":1}"
			"],\"unet\":["
			"{\"variant\":\"DeltaUNetLayer7\",\"layer\":7,\"OC\":16,\"PX\":2,\"LANES\":32,\"WAVES\":4,\"OSPLIT\":1,\"BSPLIT\":1,\"TW\":16,\"patch\":true,\"fused\":true},"
			"{\"variant\":\"DeltaUNetLayer9\",\"layer\":9,\"OC\":16,\"PX\":2,\"LANES\":32,\"WAVES\":4,\"OSPLIT\":1,\"BSPLIT\":1,\"TW\":16,\"patch\":true,\"fused\":true},"
			"{\"variant\":\"DeltaUNetLayer11\",\"layer\":11,\"OC\":16,\"PX\":2,\"LANES\":32,\"WAVES\":4,\"OSPLIT\":1,\"BSPLIT\":1,\"TW\":16,\"patch\":true,\"fused\":true}"
			"]}";

		std::string err;
		Dp4aManifest mNoFast{};
		CHECK(ParseDp4aManifestJson(makeJson("", ""), mNoFast, err));
		CHECK(mNoFast.tables.valid && !mNoFast.fastTables.valid);

		Dp4aManifest mFast{};
		CHECK(ParseDp4aManifestJson(makeJson(fastVars, fastSec), mFast, err));
		CHECK(mFast.tables.valid && mFast.fastTables.valid);
		CHECK(mFast.fastTables.conv[0][0][1].variant == "DeltaCoarseStride2" && mFast.fastTables.conv[0][0][1].WAVES == 6u);
		CHECK(mFast.fastTables.conv[0][1][1].variant == "BaseV");
		CHECK(mFast.fastTables.conv[0][2][1].variant == "DeltaRefineStride2" && mFast.fastTables.conv[0][2][1].WAVES == 1u);
		CHECK(mFast.fastTables.conv[0][3][1].variant == "DeltaRefineConv" && mFast.fastTables.conv[0][3][1].KSPLIT == 4u);
		CHECK(mFast.fastTables.conv[0][0][0].variant == "BaseV" && mFast.fastTables.conv[1][0][1].variant == "BaseV");
		CHECK(mFast.fastTables.unet[0][1][7].variant == "DeltaUNetLayer7" && mFast.fastTables.unet[0][1][7].TW == 16u);
		CHECK(mFast.fastTables.unet[0][1][9].variant == "DeltaUNetLayer9" && mFast.fastTables.unet[0][1][9].fused);
		CHECK(mFast.fastTables.unet[0][1][11].variant == "DeltaUNetLayer11" && mFast.fastTables.unet[0][1][11].patch);
		CHECK(mFast.fastTables.unet[0][1][0].variant == "BaseV" && mFast.fastTables.unet[1][1][7].variant == "BaseV");

		// The shapes for RADV, by size: they stand in for the others where there are both, and the rest stays
		const auto withSizes = [&](const std::string& medium) {
			std::string s = fastSec.substr(0u, fastSec.size() - 1u) + ",\"sizes\":[";
			for (int size = 0; size < 3; ++size)
				s += std::string(size ? "," : "") + "{\"conv\":[{\"variant\":\"AcoCoarse\",\"layer_name\":\"In224\",\"OC\":8,\"PX\":1,\"LANES\":32,\"WAVES\":3,\"KSPLIT\":3,\"channels_first\":" +
					(size == 1 ? medium : "false") + "},{\"variant\":\"AcoCoarse\",\"layer_name\":\"In64\",\"OC\":16,\"PX\":1,\"LANES\":32,\"WAVES\":2,\"KSPLIT\":1}],"
					"\"unet\":[{\"variant\":\"AcoDeep\",\"layer\":3,\"OC\":8,\"PX\":1,\"LANES\":32,\"WAVES\":4,\"OSPLIT\":1,\"BSPLIT\":1,\"TW\":0,\"patch\":true,\"fused\":false}]}";
			return s + "]}";
		};
		const std::string acoVars = fastVars + ",\"AcoCoarse\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32},\"AcoDeep\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}";
		Dp4aManifest mAco{};
		CHECK(ParseDp4aManifestJson(makeJson(acoVars, withSizes("true")), mAco, err));
		CHECK(mAco.fastTables.valid);
		for (size_t s = 0u; s < 3u; ++s)
		{
			CHECK(mAco.fastTables.conv[0][1][s].variant == "AcoCoarse" && mAco.fastTables.conv[0][1][s].channelsFirst == (s == 1u));
			CHECK(mAco.fastTables.conv[0][3][s].variant == "AcoCoarse" && mAco.fastTables.conv[0][3][s].WAVES == 2u && !mAco.fastTables.conv[0][3][s].channelsFirst);
			CHECK(mAco.fastTables.unet[0][s][3].variant == "AcoDeep" && mAco.fastTables.unet[0][s][4].variant == "BaseV");
			CHECK(mAco.fastTables.conv[1][1][s].variant == "BaseV" && mAco.fastTables.unet[1][s][3].variant == "BaseV");
		}
		CHECK(mAco.fastTables.conv[0][0][1].variant == "DeltaCoarseStride2" && mAco.fastTables.unet[0][1][7].variant == "DeltaUNetLayer7");
		CHECK(!mAco.tables.conv[0][1][1].channelsFirst && mAco.tables.conv[0][1][1].variant == "BaseV");
		Dp4aManifest mBadAco{};
		CHECK(ParseDp4aManifestJson(makeJson(acoVars, withSizes("3")), mBadAco, err));
		CHECK(mBadAco.tables.valid && !mBadAco.fastTables.valid);
		// The upsample in 16-bit lanes: only there if the table names one, and a name that isn't known takes the fast table with it
		CHECK(mAco.fastTables.up.empty() && mAco.tables.up.empty());
		std::string upSec = withSizes("true");
		upSec.back() = ',';
		Dp4aManifest mUp{}, mBadUp{};
		CHECK(ParseDp4aManifestJson(makeJson(acoVars, upSec + "\"up\":\"AcoDeep\"}"), mUp, err));
		CHECK(mUp.fastTables.valid && mUp.fastTables.up == "AcoDeep" && mUp.tables.up.empty());
		CHECK(ParseDp4aManifestJson(makeJson(acoVars, upSec + "\"up\":\"AcoNone\"}"), mBadUp, err));
		CHECK(mBadUp.tables.valid && !mBadUp.fastTables.valid);
		// The layers with fewer products: each layer once, a second shape for the last one, and nothing of the fast table if one of them is wrong
		CHECK(mUp.fastTables.products.empty() && mUp.fastTables.productRows.variant.empty());
		const auto withProducts = [&](const std::string& layers, const std::string& rows) {
			return makeJson(acoVars, upSec + "\"products\":{\"layers\":[" + layers + "],\"rows\":" + rows + "}}");
		};
		const auto product = [](const char* variant, int layer, int wide = 16, int tall = 4) {
			return std::string("{\"variant\":\"") + variant + "\",\"layer\":" + std::to_string(layer) + ",\"wide\":" + std::to_string(wide) + ",\"tall\":" + std::to_string(tall) + "}";
		};
		Dp4aManifest mProducts{};
		CHECK(ParseDp4aManifestJson(withProducts(product("AcoDeep", 0) + "," + product("AcoCoarse", 11, 32, 16), product("AcoDeep", 11, 32, 8)), mProducts, err));
		CHECK(mProducts.fastTables.valid && mProducts.fastTables.products.size() == 2u && mProducts.tables.products.empty());
		if (mProducts.fastTables.products.size() == 2u)
		{
			const auto& last = mProducts.fastTables.products[1];
			CHECK(last.variant == "AcoCoarse" && last.layer == 11u && last.wide == 32u && last.tall == 16u && mProducts.fastTables.products[0].layer == 0u);
			CHECK(mProducts.fastTables.productRows.variant == "AcoDeep" && mProducts.fastTables.productRows.tall == 8u);
		}
		for (const auto& [layers, rows] : { std::pair{ product("AcoNone", 0), product("AcoDeep", 11) }, // a name that isn't known
			std::pair{ product("AcoDeep", 1) + "," + product("AcoDeep", 1), product("AcoDeep", 11) }, // a layer twice
			std::pair{ product("AcoDeep", 12), product("AcoDeep", 11) }, std::pair{ product("AcoDeep", 1, 0), product("AcoDeep", 11) },
			std::pair{ product("AcoDeep", 1), product("AcoDeep", 10) }, std::pair{ std::string{}, product("AcoDeep", 11) } })
		{
			Dp4aManifest bad{};
			CHECK(ParseDp4aManifestJson(withProducts(layers, rows), bad, err));
			CHECK(bad.tables.valid && !bad.fastTables.valid);
		}
		CHECK(IsFastVariant("DeltaRefineConv") && IsFastVariant("AcoCoarseSmall") && !IsFastVariant("PortConvDot32In224Small") && !IsFastVariant(""));

		// Unknown variant in fast_table must discard entire fastTables while keeping base manifest valid
		std::string badSec = fastSec;
		const auto pos = badSec.find("DeltaUNetLayer11");
		CHECK(pos != std::string::npos);
		badSec.replace(pos, 16u, "UnknownVariant11");
		Dp4aManifest mBadFast{};
		CHECK(ParseDp4aManifestJson(makeJson(fastVars, badSec), mBadFast, err));
		CHECK(mBadFast.tables.valid && !mBadFast.fastTables.valid);

		// The kernels for AMD's own driver: the whole network at every size or nothing
		{ auto g = base; g.llpcKernels = true; d = ResolveFastNetworksGate(g); CHECK(!d.enabled && std::string_view(d.reason) == "amd_driver_has_its_own"); }
		const auto withLlpc = [&](int layers, const char* variant = "AcoDeep", int lanes = 32) {
			std::string s = ",\"llpc_table\":{\"lanes\":32,\"sizes\":[";
			for (int size = 0; size < 3; ++size)
			{
				s += std::string(size ? "," : "") + "{\"conv\":[";
				for (const char* layer : { "Stride2In112", "In224", "Stride2In32", "In64" })
					s += std::string(s.back() == '[' ? "" : ",") + "{\"variant\":\"AcoCoarse\",\"layer_name\":\"" + layer +
						"\",\"OC\":16,\"PX\":1,\"LANES\":" + std::to_string(lanes) + ",\"WAVES\":" + std::to_string(size + 2) + ",\"KSPLIT\":1}";
				s += "],\"unet\":[";
				for (int layer = 0; layer < layers; ++layer)
					s += std::string(layer ? "," : "") + "{\"variant\":\"" + variant + "\",\"layer\":" + std::to_string(layer) +
						",\"OC\":16,\"PX\":2,\"LANES\":32,\"WAVES\":4,\"OSPLIT\":1,\"BSPLIT\":1,\"TW\":0,\"patch\":true,\"fused\":false}";
				s += "]}";
			}
			return s + "]}";
		};
		Dp4aManifest mLlpc{};
		CHECK(ParseDp4aManifestJson(makeJson(acoVars, fastSec + withLlpc(12)), mLlpc, err));
		CHECK(mLlpc.tables.valid && mLlpc.fastTables.valid && mLlpc.llpcTables.valid && !mFast.llpcTables.valid);
		for (size_t s = 0u; s < 3u; ++s)
		{
			CHECK(mLlpc.llpcTables.conv[0][3][s].variant == "AcoCoarse" && mLlpc.llpcTables.conv[0][3][s].WAVES == s + 2u && mLlpc.llpcTables.unet[0][s][11].variant == "AcoDeep");
			CHECK(mLlpc.tables.conv[0][3][s].variant == "BaseV" && mLlpc.tables.unet[0][s][11].variant == "BaseV");
		}
		for (const std::string& section : { withLlpc(11), withLlpc(12, "AcoNone"), withLlpc(12, "AcoDeep", 64), std::string(",\"llpc_table\":3") })
		{
			Dp4aManifest bad{};
			CHECK(ParseDp4aManifestJson(makeJson(acoVars, section), bad, err));
			CHECK(bad.tables.valid && !bad.llpcTables.valid);
		}
		// The smaller U-Net's first and last layer: a section of its own, all of it or nothing, and every table has them
		const auto withScale = [&](const char* first = "Scale32", const char* last = "Scale64", int rows = 3, const char* passes = nullptr, const char* names = nullptr) {
			const auto layer = [](const char* variant, int lanes) {
				return std::string("{\"variant\":\"") + variant + "\",\"OC\":16,\"PX\":2,\"LANES\":" + std::to_string(lanes) +
					",\"WAVES\":4,\"OSPLIT\":1,\"BSPLIT\":1,\"TW\":16,\"patch\":true,\"fused\":true}";
			};
			const auto bySize = [&](const char* variant, int lanes) {
				std::string s = "[";
				for (int size = 0; size < rows; ++size)
					s += std::string(size ? "," : "") + "{\"first\":" + layer(variant, lanes) + ",\"last\":" + layer(variant, lanes) + "}";
				return s + "]";
			};
			const auto pass = [&](const char* name) {
				return std::string("{\"name\":\"") + name + "\",\"file\":\"b.spv\",\"dxil_sha256\":\"" + sha + "\",\"spv_sha256\":\"" + sha + "\",\"bytes\":64}";
			};
			return std::string(",\"scale\":{\"variants\":{") + (names ? names :
				"\"Scale32\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32},\"Scale64\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":64},"
				"\"LlpcScale\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}") + "},\"table\":[" + bySize(first, 32) + "," + bySize(last, 64) +
				"],\"llpc\":" + bySize("LlpcScale", 32) + ",\"non_conv\":[" + (passes ? passes : pass("Down") + "," + pass("Up")) + "]}";
		};
		Dp4aManifest mScale{};
		CHECK(ParseDp4aManifestJson(makeJson(acoVars, fastSec + withLlpc(12) + withScale()), mScale, err));
		CHECK(mScale.tables.hasScaled && mScale.fastTables.valid && mScale.fastTables.hasScaled && mScale.llpcTables.valid && mScale.llpcTables.hasScaled);
		CHECK(!mLlpc.tables.hasScaled && !mLlpc.fastTables.hasScaled && !mLlpc.llpcTables.hasScaled);
		CHECK(mScale.variants.size() == mLlpc.variants.size() + 3u && mScale.nonConv.size() == mLlpc.nonConv.size() + 2u);
		for (size_t s = 0u; s < 3u; ++s)
		{
			CHECK(mScale.tables.scaled[0][s].first.variant == "Scale32" && mScale.tables.scaled[1][s].last.variant == "Scale64" && mScale.tables.scaled[1][s].last.LANES == 64u);
			CHECK(mScale.fastTables.scaled[0][s].last.variant == "Scale32" && mScale.llpcTables.scaled[0][s].first.variant == "LlpcScale");
			CHECK(mScale.tables.scaled[0][s].last.fused && mScale.tables.scaled[0][s].first.TW == 16u);
		}
		for (const std::string& section : { withScale("Scale64"), withScale("Scale32", "Scale32"), withScale("BaseV"), withScale("Scale32", "Scale64", 2), withScale("Scale32", "Scale64", 3, ""),
			withScale("Scale32", "Scale64", 3, nullptr, "\"Scale32\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}"),
			withScale("Scale32", "Scale64", 3, nullptr, "\"BaseV\":{\"file\":\"b.spv\",\"rs_file\":\"r.rs\",\"lanes\":32}"), std::string(",\"scale\":{}"), std::string(",\"scale\":3") })
		{
			Dp4aManifest bad{};
			CHECK(ParseDp4aManifestJson(makeJson(acoVars, fastSec + withLlpc(12) + section), bad, err));
			CHECK(bad.tables.valid && bad.fastTables.valid && bad.llpcTables.valid && !bad.tables.hasScaled && !bad.fastTables.hasScaled && !bad.llpcTables.hasScaled);
			CHECK(bad.variants.size() == mLlpc.variants.size() && bad.nonConv.size() == mLlpc.nonConv.size());
		}
		CHECK(UsesLlpcKernels(1u, 32u, 64u, std::nullopt) && UsesLlpcKernels(2u, 32u, 64u, std::nullopt)); // VK_DRIVER_ID_AMD_PROPRIETARY, _AMD_OPEN_SOURCE
		CHECK(!UsesLlpcKernels(3u, 32u, 64u, std::nullopt) && !UsesLlpcKernels(4u, 32u, 64u, std::nullopt) && !UsesLlpcKernels(0u, 32u, 64u, std::nullopt)); // _MESA_RADV, _NVIDIA_PROPRIETARY
		CHECK(!UsesLlpcKernels(1u, 32u, 64u, "0") && UsesLlpcKernels(3u, 32u, 64u, "1") && UsesLlpcKernels(1u, 32u, 64u, "on"));
		CHECK(!UsesLlpcKernels(1u, 64u, 64u, std::nullopt) && !UsesLlpcKernels(1u, 64u, 64u, "1") && UsesLlpcKernels(5u, 8u, 32u, "1")); // cards before RDNA have waves of 64 only
		VulkanDotSupportInput amd{};
		amd.hasDevice = amd.dot4x8SignedAccelerated = amd.subgroupSizeControl = amd.computeFullSubgroups = amd.requiredSubgroupComputeStage = amd.payloadReady = true;
		amd.minSubgroupSize = 32u;
		amd.maxSubgroupSize = 64u;
		amd.vendorId = xefg_dp4a_perf::kVendorAmd;
		amd.amdArch = VulkanPolicy::AmdArch::Rdna4;
		CHECK(ResolveVulkanDotSupport(amd).waveSize == 64u);
		amd.llpcKernels = true;
		CHECK(ResolveVulkanDotSupport(amd).waveSize == 32u);
		amd.waveEnv = "64";
		CHECK(ResolveVulkanDotSupport(amd).waveSize == 32u);
	}


	// W1d-B: DXGI->OpticalResourceDesc, map stride/rows (even & odd), CBV packing, 51-word root consts
	{
		using namespace OpticalD3d12Policy;

		// DXGI format mapping
		CHECK(DxgiToOpticalVkFormat(24u) == VulkanPolicy::kOpticalVkFormatRgb10A2);
		CHECK(DxgiToOpticalVkFormat(28u) == VulkanPolicy::kOpticalVkFormatRgba8);
		CHECK(DxgiToOpticalVkFormat(10u) == 0u); // R16G16B16A16_FLOAT -> 0

		// Map stride & rows (even and odd MV sizes)
		CHECK(OpticalMapStride(1920u) == 1922u);
		CHECK(OpticalMapRows(1080u) == 1082u);
		CHECK(OpticalMapStride(65u) == 68u);
		CHECK(OpticalMapRows(37u) == 40u);
		CHECK(OpticalMapStride(64u) == 66u);
		CHECK(OpticalMapRows(36u) == 38u);
		CHECK(OpticalMap0Bytes(65u, 37u) == 68ull * 40ull * 4ull);
		CHECK(OpticalMap1Bytes(65u, 37u) == 68ull * 40ull * 8ull);

		// D3d12DescriptorInfo -> OpticalResourceDesc
		D3d12DescriptorInfo img{};
		img.resource = 0x1000u;
		img.viewFormat = 24u;
		img.viewDim = 4u;
		img.width = 2560u;
		img.height = 1440u;
		img.heap = 0x2000u;
		img.heapOffset = 4096u;
		img.placedSize = 16777216u;
		img.createdByProvider = true;
		const auto dImg = ToOpticalResourceDesc(img);
		CHECK(dImg.handle == 0x1000u && dImg.vkFormat == VulkanPolicy::kOpticalVkFormatRgb10A2);
		CHECK(dImg.viewType2d && !dImg.isBuffer && !dImg.external);
		CHECK(dImg.heap == 0x2000u && dImg.heapOffset == 4096u && dImg.memorySize == 16777216u);

		D3d12DescriptorInfo extImg = img;
		extImg.createdByProvider = false;
		CHECK(ToOpticalResourceDesc(extImg).external);

		D3d12DescriptorInfo buf{};
		buf.resource = 0x3000u;
		buf.isBuffer = true;
		buf.viewDim = 1u;
		buf.firstElement = 0u;
		buf.bytes = 65536u;
		const auto dBuf = ToOpticalResourceDesc(buf);
		CHECK(dBuf.handle == 0x3000u && dBuf.isBuffer && dBuf.memorySize == 65536u);

		// Non-zero firstElement buffer must be rejected (handle == 0)
		buf.firstElement = 4u;
		CHECK(ToOpticalResourceDesc(buf).handle == 0u);

		// CBV packing (MotionMap, WarpMap, ComposeMap) with word 60/61 = stride/rows
		uint32_t w[51]{};
		for (uint32_t i = 0; i < 51u; ++i) w[i] = 0x100u + i;
		w[12] = 65u;
		w[13] = 37u;
		w[36] = 64u;
		w[37] = 36u;
		w[38] = 1920u;
		w[39] = 1080u;
		w[46] = 64u;
		uint32_t c[18]{};
		for (uint32_t i = 0; i < 18u; ++i) c[i] = 0x200u + i;

		uint32_t cbMotion[64]{};
		PackD3d12MotionMapCbv(w, cbMotion);
		for (uint32_t i = 0; i < 51u; ++i) CHECK(cbMotion[i] == w[i]);
		CHECK(cbMotion[60] == 68u && cbMotion[61] == 40u);

		uint32_t cbWarp[64]{};
		uint32_t refWarp[32]{};
		PackD3d12WarpMapCbv(w, cbWarp);
		VulkanPolicy::PackMapWarpConstants(w, refWarp);
		for (uint32_t i = 0; i < 32u; ++i) CHECK(cbWarp[i] == refWarp[i]);
		CHECK(cbWarp[60] == 68u && cbWarp[61] == 40u);

		uint32_t cbComp[64]{};
		uint32_t refComp[48]{};
		PackD3d12ComposeMapCbv(c, w, cbComp);
		VulkanPolicy::PackOpticalComposeMapConstants(c, w, refComp);
		// 18 and 19 are the grid of the columns, which only the D3D12 shaders read
		refComp[18] = w[16] + 1u;
		refComp[19] = w[17];
		for (uint32_t i = 0; i < 48u; ++i) CHECK(cbComp[i] == refComp[i]);
		CHECK(cbComp[62] == (c[12] + 15u) / 16u && cbComp[63] == (c[13] + 15u) / 16u);
		CHECK(cbComp[60] == 68u && cbComp[61] == 40u);

		// 51-word root constant save/replay + partial offset
		RootConstWordTracker rt{};
		rt.SetConstants(32u, w, 0u);
		rt.SetConstants(19u, w + 32u, 32u);
		CHECK(rt.HasAllWords(51u));
		for (uint32_t i = 0; i < 51u; ++i) CHECK(rt.words[i] == w[i]);
		rt.SetConstant(0xCAFEBABEu, 50u);
		CHECK(rt.words[50] == 0xCAFEBABEu && (rt.validMask & (1ull << 50u)) != 0ull);
	}

	// W16-B: 8-variant warp table, manifest warp_variants parsing, xvk/D3D12 gates, and M16 RTS0 validation
	{
		using namespace VulkanPolicy;
		CHECK(kDeltaWarpVariants.size() == 8u);
		CHECK(kDeltaWarpVendorNvidia == 0x10DEu);
		CHECK(std::string_view(kDeltaWarpD3d12CrashLatchFile) == "rewritten_warp_d3d12_crash_latch.txt");
		CHECK(kDeltaWarpD3d12CrashLatchClearExecutes == 600u);

		// Lookup by program and by SHA-256 (including case-insensitivity)
		const uint32_t expectedProgs[8] = { 7423u, 7417u, 7444u, 7420u, 7472u, 7445u, 7440u, 7478u };
		for (size_t i = 0; i < 8u; ++i)
		{
			const auto& v = kDeltaWarpVariants[i];
			CHECK(v.program == expectedProgs[i]);
			CHECK(FindDeltaWarpVariantIndexByProgram(v.program) == static_cast<int>(i));
			CHECK(FindDeltaWarpVariantByProgram(v.program) == &kDeltaWarpVariants[i]);
			CHECK(FindDeltaWarpVariantIndexBySha256(v.dxilSha256) == static_cast<int>(i));
			CHECK(FindDeltaWarpVariantBySha256(v.dxilSha256) == &kDeltaWarpVariants[i]);
			CHECK(IsDeltaWarpPrimary7423(v.program) == (i == 0u));
		}
		CHECK(FindDeltaWarpVariantByProgram(7430u) == nullptr);
		CHECK(FindDeltaWarpVariantByProgram(7421u) == nullptr);
		CHECK(FindDeltaWarpVariantBySha256("0000000000000000000000000000000000000000000000000000000000000000") == nullptr);
		CHECK(FindDeltaWarpVariantBySha256("E6800A53087CD6CAE5818F27645DBBAC203C61CA016B2D4E928204E4FD9DD877") == &kDeltaWarpVariants[4]);
		CHECK(kDeltaWarpVariants[4].model == 16u && !kDeltaWarpVariants[4].packed && !kDeltaWarpVariants[4].holeMinus && kDeltaWarpVariants[4].dxilBytes == 49580u);
		CHECK(kDeltaWarpVariants[6].model == 16u && kDeltaWarpVariants[6].packed && !kDeltaWarpVariants[6].holeMinus && kDeltaWarpVariants[6].dxilBytes == 49372u);

		// Parse real third_party/delta_fg/manifest.json and verify all 8 .spv entries exist & match byte size
		{
			const std::string mfPath = "../../third_party/delta_fg/manifest.json";
			std::ifstream mfIn(mfPath, std::ios::binary);
			CHECK(mfIn.good());
			const std::string mfText((std::istreambuf_iterator<char>(mfIn)), std::istreambuf_iterator<char>());
			DeltaWarpManifest parsed{};
			CHECK(ParseDeltaWarpManifestJson(mfText, parsed));
			CHECK(parsed.valid);
			CHECK(parsed.variants[0].spvValid && parsed.variants[0].dxilValid);
			for (size_t i = 0; i < 8u; ++i)
			{
				const auto& e = parsed.variants[i];
				CHECK(e.spvValid);
				CHECK(e.program == kDeltaWarpVariants[i].program);
				CHECK(e.model == kDeltaWarpVariants[i].model);
				CHECK(e.packed == kDeltaWarpVariants[i].packed);
				CHECK(e.holeMinus == kDeltaWarpVariants[i].holeMinus);
				CHECK(e.spvFile == kDeltaWarpVariants[i].spvFile);
				std::ifstream spvIn("../../third_party/delta_fg/" + e.spvFile, std::ios::binary | std::ios::ate);
				CHECK(spvIn.good());
				CHECK(static_cast<size_t>(spvIn.tellg()) == e.spvBytes);
			}
			// Synthetic manifest with populated DXIL for 7440 and corrupted 7478 (must isolate failure to 7478 only)
			const std::string synth = R"({
				"program": 7423,
				"dxil_sha256": "4d0dee8aaa33801a863bd9b531a6713e770d33d2168dbf9dcb7d06ef31301b26",
				"spv_file": "DeltaWarp7423.spv",
				"spv_sha256": "e61015d89603693def57f0806b244b676ef177a4ab5512be5824715cbbd9698f",
				"bytes": 80996,
				"push_constant_bytes": 204,
				"warp_variants": {
					"7440": {
						"program": 7440,
						"dxil_sha256": "8bde7db0638cb99e399b6d250b2c0ce5174d28085e25ee8bd4b534c85f96ec9b",
						"model": 16,
						"packed": true,
						"hole_minus": false,
						"spv_file": "DeltaWarp7440.spv",
						"spv_sha256": "3d7d2460845dd84878ee2a9b65d9354036ebd4ea35fa53290958b0449d2a638c",
						"bytes": 92564,
						"push_constant_bytes": 204,
						"dxil_file": "DeltaWarp8bde7db0.dxil",
						"dxil_override_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
						"dxil_bytes": 48000
					},
					"7478": {
						"program": 7478,
						"dxil_sha256": "f5326c8b3443b6d62911e30012de1497e5d039f8310c0164fd56d1b456d0434a",
						"model": 16,
						"packed": true,
						"hole_minus": true,
						"spv_file": "../escape.spv",
						"spv_sha256": "62e249ddc0e4f083586557054e174aa8b68384b4659b5bd399bdd6053efb7efc",
						"bytes": 92564,
						"push_constant_bytes": 204
					}
				}
			})";
			DeltaWarpManifest sp{};
			CHECK(ParseDeltaWarpManifestJson(synth, sp));
			CHECK(sp.variants[0].spvValid && !sp.variants[0].dxilValid);
			CHECK(sp.variants[6].spvValid && sp.variants[6].dxilValid && sp.variants[6].dxilBytes == 48000u);
			CHECK(!sp.variants[7].spvValid && !sp.variants[7].dxilValid);
		}

		// xvk W16 gate truth table
		{
			DeltaWarpAllGateInput base{};
			base.vendorId = kDeltaWarpVendorAmd;
			base.driverId = kDeltaWarpDriverMesaRadv;
			base.apiVersion = kDeltaWarpMinApiVersion;
			base.maxPushConstantsSize = 256u;
			base.storageImageWriteWithoutFormat = true;
			base.minSubgroupSize = 32u;
			base.maxSubgroupSize = 64u;
			base.requiredSubgroupComputeStage = true;
			base.dotPreferred = true;
			base.dotAccelerated = true;

			// Default off
			CHECK(!ResolveDeltaWarpAllGate(base).enabled && std::string_view(ResolveDeltaWarpAllGate(base).reason) == "off_in_menu");
			// Enabled via INI on RADV
			base.iniEnabled = true;
			CHECK(ResolveDeltaWarpAllGate(base).enabled && std::string_view(ResolveDeltaWarpAllGate(base).reason) == "ok");
			// Env override off wins
			{ auto in = base; in.envOverride = "0"; CHECK(!ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "env_off"); }
			// Env override on enables when INI is off
			{ auto in = base; in.iniEnabled = false; in.envOverride = "1"; CHECK(ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "ok"); }
			// AMD Windows (non-RADV) requires allowUntested and respects crashLatched
			{ auto in = base; in.driverId = 1u; CHECK(!ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "not_radv"); }
			{ auto in = base; in.driverId = 1u; in.allowUntested = true; CHECK(ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "ok_untested"); }
			{ auto in = base; in.driverId = 1u; in.allowUntested = true; in.crashLatched = true; CHECK(!ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "latched"); }
			// None of the seven has run on RADV either: the latch holds there too
			{ auto in = base; in.crashLatched = true; CHECK(!ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "latched"); }
			// NVIDIA with HW int8 dot product (no subgroup32 or RADV requirement)
			{
				DeltaWarpAllGateInput nv{};
				nv.vendorId = kDeltaWarpVendorNvidia;
				nv.apiVersion = kDeltaWarpMinApiVersion;
				nv.maxPushConstantsSize = 256u;
				nv.storageImageWriteWithoutFormat = true;
				nv.dotAccelerated = true;
				nv.iniEnabled = true;
				CHECK(ResolveDeltaWarpAllGate(nv).enabled && std::string_view(ResolveDeltaWarpAllGate(nv).reason) == "ok_untested");
				nv.crashLatched = true;
				CHECK(!ResolveDeltaWarpAllGate(nv).enabled && std::string_view(ResolveDeltaWarpAllGate(nv).reason) == "latched");
				nv.crashLatched = false;
				nv.dotAccelerated = false;
				CHECK(!ResolveDeltaWarpAllGate(nv).enabled && std::string_view(ResolveDeltaWarpAllGate(nv).reason) == "dot_not_accelerated");
			}
			// Intel rejected even with env=1, and only let through with the option for untested GPUs, with what AMD's need
			{ auto in = base; in.vendorId = 0x8086u; in.envOverride = "1"; CHECK(!ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "unsupported_vendor"); }
			{
				auto in = base; in.vendorId = 0x8086u; in.driverId = 5u; in.iniEnabled = in.allowUntested = in.dotAccelerated = true; in.dotPreferred = false;
				in.minSubgroupSize = 8u; in.maxSubgroupSize = 32u;
				CHECK(ResolveDeltaWarpAllGate(in).enabled && std::string_view(ResolveDeltaWarpAllGate(in).reason) == "ok_untested");
				in.maxSubgroupSize = 16u;
				CHECK(std::string_view(ResolveDeltaWarpAllGate(in).reason) == "no_subgroup32");
				in.maxSubgroupSize = 32u; in.crashLatched = true;
				CHECK(std::string_view(ResolveDeltaWarpAllGate(in).reason) == "latched");
			}
		}

		// D3D12 W16 gate truth table
		{
			DeltaWarpD3d12AllGateInput base{};
			base.vendorId = kDeltaWarpVendorAmd;
			base.shaderModelQueryOk = true;
			base.highestShaderModel = kDeltaWarpD3d12MinShaderModel;
			base.waveQueryOk = true;
			base.waveLaneCountMin = 32u;
			base.waveLaneCountMax = 64u;
			base.programLoaded = true;

			CHECK(!ResolveDeltaWarpD3d12AllGate(base).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(base).reason) == "off_in_menu");
			base.iniEnabled = true;
			CHECK(ResolveDeltaWarpD3d12AllGate(base).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(base).reason) == "ok");
			{ auto in = base; in.envOverride = "0"; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "env_off"); }
			{ auto in = base; in.isXvkDevice = true; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "vulkan_route"); }
			{ auto in = base; in.isXmxPort = true; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "xmx_port"); }
			{ auto in = base; in.vendorId = 0x8086u; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "unsupported_vendor"); }
			{ auto in = base; in.crashLatched = true; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "latched"); }
			{ auto in = base; in.highestShaderModel = 0x63u; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "sm"); }
			{ auto in = base; in.waveLaneCountMin = 64u; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "wave"); }
			{ auto in = base; in.programLoaded = false; CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "no_program"); }
			// Windows' software renderer, for the workflow alone, and still by the menu's setting
			{
				auto in = base;
				in.vendorId = 0x1414u;
				CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled);
				in.softwareTest = true;
				CHECK(ResolveDeltaWarpD3d12AllGate(in).enabled);
				in.iniEnabled = false;
				CHECK(!ResolveDeltaWarpD3d12AllGate(in).enabled);
				DeltaWarpD3d12GateInput one{};
				one.vendorId = 0x1414u;
				one.shaderModelQueryOk = one.programLoaded = one.iniEnabled = true;
				one.highestShaderModel = kDeltaWarpD3d12MinShaderModel;
				CHECK(!ResolveDeltaWarpD3d12Gate(one).enabled);
				one.softwareTest = true;
				CHECK(ResolveDeltaWarpD3d12Gate(one).enabled);
				one.programLoaded = false;
				CHECK(!ResolveDeltaWarpD3d12Gate(one).enabled);
			}
			// NVIDIA allowed without wave query
			{
				auto nv = base;
				nv.vendorId = kDeltaWarpVendorNvidia;
				nv.waveQueryOk = false;
				nv.waveLaneCountMin = 0u;
				nv.waveLaneCountMax = 0u;
				CHECK(ResolveDeltaWarpD3d12AllGate(nv).enabled && std::string_view(ResolveDeltaWarpD3d12AllGate(nv).reason) == "ok");
			}
			// Model 16 with 10 bits goes by RewrittenWarpD3D12 too, on the XMX Port path as well, and still by everything that the card has to have
			for (const DeltaWarpVariantInfo& v : kDeltaWarpVariants)
				CHECK(DeltaWarpGivesTheSameImage(v) == (v.program == 7472u || v.program == 7445u));
			CHECK(DeltaWarpD3d12Asked(true, nullptr) && !DeltaWarpD3d12Asked(false, nullptr) && !DeltaWarpD3d12Asked(true, "0") && DeltaWarpD3d12Asked(false, "1"));
			for (const uint32_t vendor : { kDeltaWarpVendorAmd, kDeltaWarpVendorNvidia })
			{
				auto same = base;
				same.vendorId = vendor;
				same.iniEnabled = false;
				same.sameImage = true;
				CHECK(!ResolveDeltaWarpD3d12AllGate(same).enabled);
				same.firstAsked = true;
				CHECK(ResolveDeltaWarpD3d12AllGate(same).enabled);
				{ auto in = same; in.sameImage = false; CHECK(std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "off_in_menu"); }
				{ auto in = same; in.envOverride = "0"; CHECK(ResolveDeltaWarpD3d12AllGate(in).enabled); } // XEFG_DELTA_WARP_ALL=0 is about the others
				{ auto in = same; in.isXmxPort = true; CHECK(ResolveDeltaWarpD3d12AllGate(in).enabled); }
				{ auto in = same; in.isXvkDevice = true; CHECK(std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "vulkan_route"); }
				{ auto in = same; in.crashLatched = true; CHECK(std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "latched"); }
				{ auto in = same; in.programLoaded = false; CHECK(std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "no_program"); }
				{ auto in = same; in.vendorId = 0x8086u; CHECK(std::string_view(ResolveDeltaWarpD3d12AllGate(in).reason) == "unsupported_vendor"); }
			}
		}

		// ValidateDeltaWarpDxilContainer M18 vs M16 RTS0 discrimination
		{
			std::ifstream dxIn("../../third_party/delta_fg/DeltaWarp4d0dee8a.dxil", std::ios::binary);
			CHECK(dxIn.good());
			std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(dxIn)), std::istreambuf_iterator<char>());
			std::string reason;
			CHECK(ValidateDeltaWarpDxilContainer(bytes.data(), bytes.size(), &reason, 18u) && reason == "ok");
			CHECK(!ValidateDeltaWarpDxilContainer(bytes.data(), bytes.size(), &reason, 16u) && reason == "bad_rts0_tables");
			CHECK(!ValidateDeltaWarpDxilContainer(bytes.data(), bytes.size(), &reason, 17u) && reason == "bad_model");
		}
	}

	// Generated frames along the camera's turn: a word for the shaders, and what they make of it
	{
		using Matrix = std::array<float, 16>;
		// The camera's axes to the right, up and ahead in a world whose y goes up, after a turn around the ones to the right, down and ahead of it as
		// it was, and then the matrix that FrameGenerator.cpp and VulkanRuntime.cpp give XeFG
		const auto view = [](double right, double down, double ahead) {
			const double angle = std::sqrt(right * right + down * down + ahead * ahead), k = angle > 0.0 ? 1.0 / angle : 0.0;
			const double a = right * k, b = down * k, c = ahead * k, s = std::sin(angle), co = std::cos(angle), q = 1.0 - co;
			const double m[3][3] = { { co + a * a * q, a * b * q - c * s, a * c * q + b * s }, { a * b * q + c * s, co + b * b * q, b * c * q - a * s },
				{ a * c * q - b * s, b * c * q + a * s, co + c * c * q } };
			// Rows: where the world's point goes. Its columns are the first camera's axes
			Matrix out{};
			for (int axis = 0; axis < 3; ++axis)
				for (int i = 0; i < 3; ++i)
					out[i * 4 + axis] = static_cast<float>(m[axis][i] * ((axis == 1) == (i == 1) ? 1.0 : -1.0));
			out[15] = 1.0f;
			return out;
		};
		const auto projection = [](double fov) { // from the top to the bottom
			Matrix out{};
			VulkanPolicy::Projection(16.0f / 9.0f, 0.1f, 1000.0f, static_cast<float>(fov), true, out.data());
			return out;
		};
		constexpr double kDegree = 3.14159265358979323846 / 180.0;
		const Matrix straight = view(0.0, 0.0, 0.0), usual = projection(1.0);
		const auto word = [&](const Matrix& before, const Matrix& now, const Matrix& how) { return CurvedFrames::TurnWord(CurvedFrames::TurnOf(before.data(), now.data()), how.data()); };

		const auto turn = CurvedFrames::TurnOf(view(0.1, 0.0, 0.0).data(), view(0.1, 0.0, 0.0).data());
		CHECK(turn.known && turn.right == 0.0 && std::fabs(turn.down) < 1e-6 && std::fabs(turn.ahead) < 1e-6);
		for (const auto& w : { std::array{ 0.06, 0.0, 0.0 }, std::array{ 0.0, -0.1, 0.0 }, std::array{ 0.02, 0.09, -0.03 }, std::array{ 0.0, 0.0, 0.2 } })
		{
			const auto t = CurvedFrames::TurnOf(straight.data(), view(w[0], w[1], w[2]).data());
			CHECK(t.known && std::fabs(t.right - w[0]) < 1e-5 && std::fabs(t.down - w[1]) < 1e-5 && std::fabs(t.ahead - w[2]) < 1e-5);
		}
		// What isn't a camera or isn't a turn: no word, and the frames stay as they are
		const Matrix none{};
		Matrix bent = view(0.0, 0.05, 0.0), flat = usual;
		bent[0] *= 1.1f;
		flat[15] = 1.0f;
		CHECK(!CurvedFrames::TurnOf(none.data(), straight.data()).known && !CurvedFrames::TurnOf(straight.data(), none.data()).known && !CurvedFrames::TurnOf(straight.data(), bent.data()).known);
		CHECK(word(none, none, usual) == 0u && word(straight, straight, usual) == 0u && word(straight, view(0.0, 0.05 * kDegree, 0.0), usual) == 0u);
		CHECK(word(straight, view(0.0, 25.0 * kDegree, 0.0), usual) == 0u && word(straight, view(0.0, 0.05, 0.0), flat) == 0u && word(straight, view(0.0, 0.05, 0.0), none) == 0u);
		CHECK(word(straight, view(0.0, 0.05, 0.0), usual) != 0u);
		Matrix nan = straight;
		nan[5] = std::numeric_limits<float>::quiet_NaN();
		CHECK(!CurvedFrames::TurnOf(nan.data(), straight.data()).known && !CurvedFrames::TurnOf(straight.data(), nan.data()).known);

		// Off, held back by the measurement, after a cut, or once XeFG is through: nothing
		CurvedFrames::Begin(straight.data(), view(0.0, 0.05, 0.0).data(), usual.data(), false);
		CHECK(CurvedFrames::Word() == 0u && CurvedFrames::gCamera == CurvedFrames::Camera::Unknown);
		CurvedFrames::gOn = true;
		CurvedFrames::Begin(straight.data(), view(0.0, 0.05, 0.0).data(), usual.data(), true);
		CHECK(CurvedFrames::Word() == 0u);
		CurvedFrames::Begin(straight.data(), view(0.0, 0.05, 0.0).data(), usual.data(), false);
		CHECK(CurvedFrames::Word() == word(straight, view(0.0, 0.05, 0.0), usual) && CurvedFrames::gCamera == CurvedFrames::Camera::Known);
		CurvedFrames::Count();
		CurvedFrames::End();
		CurvedFrames::Count();
		CHECK(CurvedFrames::Word() == 0u && CurvedFrames::gFrames == 1u);
		CurvedFrames::gSuspended = true;
		CurvedFrames::Begin(straight.data(), view(0.0, 0.05, 0.0).data(), usual.data(), false);
		CHECK(CurvedFrames::Word() == 0u);
		CurvedFrames::gSuspended = false;
		CurvedFrames::Begin(none.data(), none.data(), usual.data(), false);
		CHECK(CurvedFrames::Word() == 0u && CurvedFrames::gCamera == CurvedFrames::Camera::None);
		CurvedFrames::End();
		CurvedFrames::gOn = false;

		// Points of a scene, near and far: how far the straight line has them from where they are in between, and how far the shaders do
		constexpr double W = 1920.0, H = 1080.0;
		turn_shaders::inverseSize = { 1.0 / W, 1.0 / H };
		uint32_t seed = 7u;
		const auto random = [&](double lo, double hi) { seed = seed * 1664525u + 1013904223u; return lo + (hi - lo) * (seed >> 8) / 16777216.0; };
		struct Off { double line = 0.0, curve = 0.0, most = 0.0; };
		// mirrored: the game's camera has its axis to the right the other way round
		const auto off = [&](std::array<double, 3> degrees, double fov, double t, std::array<double, 3> walk, bool mirrored = false) {
			const std::array<double, 3> w{ degrees[0] * kDegree, degrees[1] * kDegree, degrees[2] * kDegree };
			const double f = H * 0.5 / std::tan(fov * 0.5);
			Matrix now = view(w[0], w[1], w[2]), before = straight;
			if (mirrored)
				for (int i = 0; i < 3; ++i) now[i * 4] = -now[i * 4], before[i * 4] = -before[i * 4];
			turn_shaders::given = word(before, now, projection(fov));
			turn_shaders::ratio = t / (1.0 - t);
			Off out;
			int count = 0;
			for (int n = 0; n < 4000; ++n)
			{
				// Where it is at the time in between, and so in the world
				const double x = random(0.0, W), y = random(0.0, H), z = random(1.5, 60.0);
				const double p[3] = { (x - W * 0.5) / f * z, (y - H * 0.5) / f * z, z };
				const auto camera = [&](double at) { // rows: the axes to the right, down and ahead
					const Matrix v = view(w[0] * at, w[1] * at, w[2] * at);
					std::array<std::array<double, 3>, 3> m{};
					for (int a = 0; a < 3; ++a)
						for (int i = 0; i < 3; ++i) m[a][i] = v[i * 4 + a] * ((a == 1) == (i == 1) ? 1.0 : -1.0);
					return m;
				};
				const auto middle = camera(t);
				double world[3];
				for (int i = 0; i < 3; ++i) world[i] = middle[0][i] * p[0] + middle[1][i] * p[1] + middle[2][i] * p[2] + walk[i] * t;
				const auto seen = [&](double at, double* to) {
					const auto m = camera(at);
					double q[3];
					for (int a = 0; a < 3; ++a) q[a] = m[a][0] * (world[0] - walk[0] * at) + m[a][1] * (world[1] - walk[1] * at) + m[a][2] * (world[2] - walk[2] * at);
					to[0] = q[0] / q[2] * f + W * 0.5;
					to[1] = q[1] / q[2] * f + H * 0.5;
					return q[2] > 0.1 && to[0] > 0.0 && to[0] < W && to[1] > 0.0 && to[1] < H;
				};
				double a[2], b[2];
				if (!seen(0.0, a) || !seen(1.0, b))
					continue;
				const turn_shaders::vec2 here{ x, y }, by{ b[0] - a[0], b[1] - a[1] };
				const auto g = turn_shaders::glsl::turnedBy(here, by), h = turn_shaders::hlsl::turnedBy(here, by);
				if (turn_shaders::given != 0u)
					CHECK(std::fabs(g.x - h.x) < 1e-6 && std::fabs(g.y - h.y) < 1e-6);
				// What the older frame has at the place that is looked at should be this point
				const double line[2] = { x - t * by.x - a[0], y - t * by.y - a[1] };
				const auto shift = turn_shaders::given != 0u ? g : turn_shaders::vec2{ 0.0, 0.0 };
				const double curve = std::hypot(line[0] + shift.x, line[1] + shift.y);
				out.line += std::hypot(line[0], line[1]);
				out.curve += curve;
				out.most = std::max(out.most, curve);
				++count;
			}
			out.line /= std::max(count, 1);
			out.curve /= std::max(count, 1);
			return out;
		};
		const double wide = 58.7155 * kDegree; // 90 degrees from the left to the right
		const Off side = off({ 0.0, 6.0, 0.0 }, wide, 0.5, {});
		CHECK(side.line > 1.5 && side.curve < 0.06 && side.most < 0.25);
		const Off first = off({ 0.0, -6.0, 0.0 }, wide, 0.25, {}), last = off({ 0.0, -6.0, 0.0 }, wide, 0.75, {});
		CHECK(first.line > 1.0 && first.curve < 0.1 && last.line > 1.0 && last.curve < 0.1);
		const Off both = off({ 3.0, 4.0, 0.0 }, wide, 0.5, {});
		CHECK(both.line > 0.8 && both.curve < 0.06);
		const Off roll = off({ 0.0, 0.0, 5.0 }, wide, 0.5, {});
		CHECK(roll.line > 0.4 && roll.curve < 0.15 * roll.line);
		const Off fast = off({ 0.0, 10.0, 0.0 }, 80.0 * kDegree, 0.5, {});
		CHECK(fast.line > 4.0 && fast.curve < 0.05 * fast.line);
		const Off walking = off({ 0.0, 6.0, 0.0 }, wide, 0.5, { 0.1, 0.0, 0.1 });
		CHECK(walking.line > 1.0 && walking.curve < 0.35 * walking.line);
		// A camera that says the turn goes the other way changes nothing
		const Off other = off({ 0.0, 6.0, 0.0 }, wide, 0.5, {}, true);
		CHECK(std::fabs(other.curve - other.line) < 1e-9);
		// What doesn't move on the screen stays: a weapon, the interface
		turn_shaders::given = word(straight, view(0.0, 0.1, 0.0), usual);
		const auto still = turn_shaders::glsl::turnedBy({ 1500.0, 200.0 }, { 0.0, 0.0 });
		CHECK(turn_shaders::given != 0u && still.x == 0.0 && still.y == 0.0);

		// Each of those shaders has one that it goes in place of, and no other
		for (const char* turned : VulkanPolicy::kTurnShaderNames)
		{
			int of = 0;
			for (const char* name : VulkanPolicy::kOpticalShaderNames) of += VulkanPolicy::TurnsFor(turned, name);
			for (const char* name : VulkanPolicy::kSharpHudShaderNames) of += VulkanPolicy::TurnsFor(turned, name);
			for (const char* name : VulkanPolicy::kModeShaderNames) of += VulkanPolicy::TurnsFor(turned, name);
			for (const char* name : VulkanPolicy::kModel16ShaderNames) of += VulkanPolicy::TurnsFor(turned, name);
			CHECK(of == 1);
		}
		// Sharper motion's for AMD's Windows driver: one for each of its compositions and for nothing else, by columns or not
		{
			std::array<int, VulkanPolicy::kStraightShaders> uses{};
			const auto look = [&](const char* const* names, uint32_t count) {
				for (uint32_t i = 0; i < count; ++i)
				{
					const std::string_view name = names[i];
					const uint32_t k = VulkanPolicy::StraightFor(name);
					CHECK((k < VulkanPolicy::kStraightShaders) == (name.substr(0u, 10u) == "DeltaSharp"));
					if (k < VulkanPolicy::kStraightShaders)
						++uses[k];
				}
			};
			look(VulkanPolicy::kOpticalShaderNames, 8u);
			look(VulkanPolicy::kSharpHudShaderNames, VulkanPolicy::kSharpHudShaders);
			look(VulkanPolicy::kModeShaderNames, VulkanPolicy::kModeShaders);
			look(VulkanPolicy::kModel16ShaderNames, VulkanPolicy::kModel16Shaders);
			for (uint32_t k = 0u; k < VulkanPolicy::kStraightShaders; ++k)
				CHECK(uses[k] == (k < 4u ? 2 : 1));
			const auto is = [](const char* name) { return std::string_view(VulkanPolicy::kStraightShaderNames[VulkanPolicy::StraightFor(name)]); };
			CHECK(is("DeltaSharpColumnsHud") == "DeltaSharpQuadsHudStraight" && is("DeltaSharpFull") == "DeltaSharpFullStraight" && is("DeltaSharpQuads16List") == "DeltaSharpQuads16ListStraight");
		}
		// And what Cleaner UI's tiles are composed with has one, with a picture of its own as well: beside the warp they'd be off by the turn
		for (const char* name : { "DeltaQuadsList", "DeltaQuadsMade", "DeltaQuads16List", "DeltaQuads16Made", "DeltaComposeQuads", "DeltaQuads16",
				"DeltaQuadsDrawn", "DeltaQuadsMarks", "DeltaQuads16Drawn", "DeltaQuads16Marks",
				"DeltaQuadsReads", "DeltaQuadsReadsMade", "DeltaQuads16Reads", "DeltaQuads16ReadsMade" })
			CHECK(std::any_of(std::begin(VulkanPolicy::kTurnShaderNames), std::end(VulkanPolicy::kTurnShaderNames), [&](const char* turned) { return VulkanPolicy::TurnsFor(turned, name); }));
		CHECK(!VulkanPolicy::TurnsFor("DeltaWarpMapHdrTurn", "DeltaWarpMap") && !VulkanPolicy::TurnsFor("DeltaWarpMap", "DeltaWarpMap"));
	}

	// NVIDIA's driver is asked to finish its optimization, until it has had enough or for two minutes, and again for new shaders
	{
		using Call = DriverOptimize::Call;
		// The driver wants frames for `wants` ms from each new pipeline on. How long it was asked for, how often, and whether it's on in the end
		struct Run { uint64_t asked = 0, calls = 0; bool on = false; };
		const auto play = [](DriverOptimize& d, uint64_t from, uint64_t lasts, uint64_t wants, uint32_t created, bool enabled = true, bool works = true) {
			Run r{};
			for (uint64_t now = from; now < from + lasts; now += 16u)
				if (const Call call = d.Next(now, enabled, created); call != Call::None)
				{
					++r.calls;
					d.Answer(now, call, works, now - from < wants);
					if (call == Call::Ask)
						r.asked = now - from;
				}
			r.on = d.On();
			return r;
		};
		DriverOptimize d;
		Run r = play(d, 1000u, 200000u, 5000u, 60u);
		CHECK(r.asked >= 34000u && r.asked < 37000u && !r.on && r.calls < 40u); // 30 s after it wanted no more
		CHECK(d.Watches(1000u + r.asked + 59000u) && !d.Watches(1000u + r.asked + 61000u));
		r = play(d, 300000u, 5000u, 0u, 60u);
		CHECK(r.calls == 0u && !r.on); // nothing new
		r = play(d, 400000u, 200000u, 1000000u, 61u);
		CHECK(r.asked >= 119000u && r.asked < 122000u && !r.on); // one that never has enough
		r = play(d, 700000u, 3000u, 1000000u, 62u);
		CHECK(r.on);
		r = play(d, 703000u, 3000u, 1000000u, 62u, false);
		CHECK(r.calls == 1u && !r.on); // turned off meanwhile: once back to the driver
		r = play(d, 706000u, 3000u, 1000000u, 62u);
		CHECK(r.on);

		DriverOptimize refused;
		r = play(refused, 1000u, 60000u, 0u, 1u, true, false);
		CHECK(r.calls == 1u && !r.on);
		DriverOptimize never;
		never.Never();
		CHECK(play(never, 1000u, 60000u, 0u, 1u).calls == 0u);
		DriverOptimize news;
		CHECK(news.Next(0u, true, 1u) == Call::Ask && news.Answer(0u, Call::Ask, true, true));
		CHECK(news.Next(999u, true, 1u) == Call::None && news.Next(1000u, true, 1u) == Call::Ask && !news.Answer(1000u, Call::Ask, true, true));
		CHECK(news.Next(2000u, true, 1u) == Call::Ask && news.Answer(2000u, Call::Ask, true, false));

		// Where a rewritten warp runs it stays asked for, without the generator's time in the log all along, until the frames stop
		DriverOptimize held;
		uint64_t now = 1000u;
		uint32_t calls = 0u, left = 0u;
		for (; now < 601000u; now += 16u)
			if (const Call call = held.Next(now, true, 1u, true); call != Call::None)
			{
				++calls;
				left += call == Call::Leave;
				held.Answer(now, call, true, now < 6000u);
			}
		CHECK(held.On() && left == 0u && calls > 580u && calls < 602u && !held.Watches(now) && !held.Idle(now));
		CHECK(!held.Idle(now + 9000u) && held.Idle(now + 11000u));
		CHECK(held.Answer(now + 11000u, Call::Leave, true, false) && !held.On() && !held.Idle(now + 30000u));
		CHECK(held.Next(now + 40000u, true, 1u, true) == Call::Ask && held.Answer(now + 40000u, Call::Ask, true, false) && held.Watches(now + 41000u));
		// The warp is turned off, or the whole of it: back to the driver, once
		CHECK(held.Next(now + 40016u, true, 1u, false) == Call::Leave && held.Answer(now + 40016u, Call::Leave, true, false) && held.Next(now + 40032u, true, 1u, false) == Call::None);
		CHECK(held.Next(now + 41000u, true, 1u, true) == Call::Ask && held.Answer(now + 41000u, Call::Ask, true, false) && held.Next(now + 41016u, false, 1u, true) == Call::Leave);

		TimeChange t;
		const auto frames = [&](double ms) { double told = 0.0; for (uint32_t i = 0u; i < TimeChange::kFrames; ++i) told += t.Add(ms); return told; };
		CHECK(std::fabs(frames(4.0) - 4.0) < 1e-6 && frames(4.3) == 0.0 && std::fabs(frames(3.5) - 3.5) < 1e-6 && t.Add(0.0) == 0.0 && frames(3.6) == 0.0);
	}

	// The frame time that Intel's swap chain is told, without the game's hitches
	{
		using xefg_host_frame_time::Smoother;
		Smoother s;
		double now = 0.0;
		const auto next = [&](float ms) { now += ms; return s.Next(ms, now); };
		CHECK(next(16.0f) == 16.0f);
		for (int i = 0; i < 20; ++i)
			next(16.0f);
		// A hitch of 90 ms moves it by a thirty-second, and it's back within a few pictures
		const float hitch = next(90.0f);
		CHECK(std::fabs(hitch - 16.5f) < 0.01f);
		for (int i = 0; i < 16; ++i)
			next(16.0f);
		CHECK(std::fabs(next(16.0f) - 16.0f) < 0.06f);
		// Uneven pictures: what it's told is ten times as even, and as long on average
		double sum = 0.0, most = 0.0;
		for (int i = 0; i < 400; ++i)
		{
			const float told = next(i % 2 ? 14.0f : 18.0f);
			if (i >= 200)
			{
				sum += told / 200.0;
				most = (std::max)(most, std::fabs(told - 16.0));
			}
		}
		CHECK(std::fabs(sum - 16.0) < 0.05 && most < 0.2);
		// A game that is half as quick from now on: there after a second
		double since = 0.0;
		float told = 0.0f;
		while (since < 1000.0)
		{
			told = next(32.0f);
			since += 32.0;
		}
		CHECK(told > 31.0f && told <= 32.0f);
		// After a pause it begins anew, and nothing said stays nothing said
		CHECK(next(400.0f) == 400.0f && next(10.0f) == 10.0f);
		now += 300.0;
		CHECK(s.Next(20.0f, now) == 20.0f);
		CHECK(s.Next(0.0f, now + 16.0) == 0.0f && s.Next(20.0f, now + 32.0) == 20.0f);
	}

	// A refused pipeline is asked for again without the driver's optimizer
	{
		struct Info { uint32_t flags = 0u; };
		struct Driver
		{
			int first, second, calls = 0;
			uint32_t flags[2]{};
			int operator()(int, int, uint32_t, const Info* info, const void*, int* pipeline)
			{
				flags[calls] = info->flags;
				const int result = calls++ == 0 ? first : second;
				*pipeline = result == 0 ? 7 : 0;
				return result;
			}
		};
		const auto ask = [](Driver& driver, int& pipeline, uint32_t flags = 0u) {
			return VulkanPolicy::CreateComputePipeline([&](auto... a) { return driver(a...); }, 1, 2, Info{ flags }, &pipeline);
		};
		int made = 0;
		{ Driver d{ 0, 0 }; CHECK(ask(d, made) == 0 && made == 7 && d.calls == 1 && d.flags[0] == 0u); }
		{ Driver d{ -13, 0 }; CHECK(ask(d, made) == 0 && made == 7 && d.calls == 2 && d.flags[0] == 0u && d.flags[1] == 1u); }
		{ Driver d{ -3, -13 }; CHECK(ask(d, made) == -3 && made == 0 && d.calls == 2); }
		{ Driver d{ -4, 0 }; CHECK(ask(d, made) == -4 && d.calls == 1); }
		{ Driver d{ -2, 0 }; CHECK(ask(d, made) == -2 && d.calls == 1); }
		{ Driver d{ -13, 0 }; CHECK(ask(d, made, 1u) == -13 && d.calls == 1); }
	}

	// RDNA 4's matrix kernels that take less of a group's memory
	{
		using VulkanPolicy::LeanKernel;
		using VulkanPolicy::LeanKernelOf;
		using VulkanPolicy::WantsLeanKernels;
		CHECK(LeanKernelOf(2u) == LeanKernel::Lean && LeanKernelOf(3u) == LeanKernel::Lean && LeanKernelOf(9u) == LeanKernel::Registers);
		for (uint32_t kernel = 0u; kernel < 16u; ++kernel)
			CHECK((LeanKernelOf(kernel) == LeanKernel::None) == (kernel != 2u && kernel != 3u && kernel != 9u));
		// The one with the sums in registers is another shader only where the usual one isn't that already
		CHECK(!VulkanPolicy::CoopMatLayerWantsReg(true, false, true, 9u, false, VulkanPolicy::Rdna3RegMode::AllReg));
		CHECK(VulkanPolicy::CoopMatLayerWantsReg(true, false, true, 2u, false, VulkanPolicy::Rdna3RegMode::AllReg) && VulkanPolicy::CoopMatLayerWantsReg(true, false, true, 3u, false, VulkanPolicy::Rdna3RegMode::AllReg));
		CHECK(WantsLeanKernels(true, true, false, L"") && WantsLeanKernels(true, true, false, L"1") && !WantsLeanKernels(true, true, false, L"0"));
		CHECK(!WantsLeanKernels(false, true, false, L"1") && !WantsLeanKernels(true, false, false, L"") && !WantsLeanKernels(true, true, true, L""));
	}

	// How evenly the picture moves through the generated frames
	{
		constexpr size_t kPixels = 480u;
		const auto frames = [&](std::initializer_list<double> at, double speed = 4.0) {
			std::vector<float> all;
			for (const double t : at)
				for (size_t x = 0u; x < kPixels; ++x)
					all.push_back(static_cast<float>(0.5 + 0.2 * std::sin(0.02 * (static_cast<double>(x) - speed * t)) + 0.1 * std::sin(0.055 * (static_cast<double>(x) - speed * t))));
			return all;
		};
		const auto near = [](double a, double b, double by) { return std::fabs(a - b) < by; };
		{
			EvenSteps s;
			for (uint32_t i = 0u; i < EvenSteps::kPairs; ++i)
			{
				CHECK(!s.Ready());
				const double t = i;
				CHECK(s.Add(frames({ t, t + 1.0 / 3.0, t + 2.0 / 3.0, t + 1.0 }).data(), kPixels, 2u));
			}
			CHECK(s.Ready() && s.Pairs() == EvenSteps::kPairs && s.Generated() == 2u);
			CHECK(near(s.Share(0u), 100.0 / 3.0, 0.5) && near(s.Share(1u), 100.0 / 3.0, 0.5) && near(s.Share(2u), 100.0 / 3.0, 0.5) && s.Worst() < 0.02);
			// One of eight with a cut in it changes nothing much
			EvenSteps cut;
			for (uint32_t i = 0u; i < EvenSteps::kPairs; ++i)
				CHECK(cut.Add((i == 5u ? frames({ 0.0, 400.0, 400.0, 400.0 }) : frames({ 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 })).data(), kPixels, 2u));
			CHECK(cut.Worst() < 0.02);
			// Another number of generated frames begins anew
			CHECK(cut.Add(frames({ 0.0, 0.5, 1.0 }).data(), kPixels, 1u) && cut.Pairs() == 1u && !cut.Ready() && near(cut.Share(0u), 50.0, 0.5) && cut.Share(2u) == 0.0);
		}
		{
			EvenSteps s; // two that are the same
			CHECK(s.Add(frames({ 0.0, 0.5, 0.5, 1.0 }).data(), kPixels, 2u));
			CHECK(near(s.Share(0u), 50.0, 0.5) && s.Share(1u) == 0.0 && near(s.Share(2u), 50.0, 0.5) && s.Worst() == 1.0);
		}
		{
			EvenSteps s; // the older real one again
			CHECK(s.Add(frames({ 0.0, 0.0, 1.0 }).data(), kPixels, 1u) && s.Share(0u) == 0.0 && near(s.Share(1u), 100.0, 0.01) && near(s.Worst(), 1.0, 0.01));
		}
		{
			EvenSteps s; // nothing that moves, nothing that is a number, nothing at all
			CHECK(!s.Add(frames({ 0.0, 0.0, 0.0, 0.0 }).data(), kPixels, 2u) && !s.Add(frames({ 0.0, 0.005, 0.01, 0.015 }, 1.0).data(), kPixels, 2u));
			auto broken = frames({ 0.0, 0.5, 1.0 });
			broken[700] = std::numeric_limits<float>::quiet_NaN();
			CHECK(!s.Add(broken.data(), kPixels, 1u) && !s.Add(broken.data(), 0u, 1u) && !s.Add(broken.data(), kPixels, 0u) && !s.Add(broken.data(), kPixels, EvenSteps::kGenerated + 1u));
			CHECK(s.Pairs() == 0u && s.Worst() == 0.0);
		}
		for (const uint32_t height : { 180u, 360u, 1080u, 1440u, 2160u })
			for (uint32_t i = 0u; i < EvenSteps::kRows; ++i)
				CHECK(EvenSteps::Row(i, height) < height && EvenSteps::Row(i, height) >= height / 20u && (i == 0u || EvenSteps::Row(i, height) > EvenSteps::Row(i - 1u, height)));
		const uint8_t white[8] = { 255u, 255u, 255u, 255u, 255u, 255u, 255u, 255u }, red[4] = { 255u, 0u, 0u, 255u }, one[8] = { 0u, 0x3Cu, 0u, 0x3Cu, 0u, 0x3Cu, 0u, 0x3Cu };
		CHECK(near(EvenSteps::Light(24u, white), 1.0, 1e-5) && near(EvenSteps::Light(28u, white), 1.0, 1e-5) && near(EvenSteps::Light(87u, white), 1.0, 1e-5));
		CHECK(near(EvenSteps::Light(28u, red), 0.2126, 1e-5) && near(EvenSteps::Light(87u, red), 0.0722, 1e-5) && near(EvenSteps::Light(10u, one), 0.5, 1e-5) && EvenSteps::Light(10u, white) == 0.0f);
		CHECK(EvenSteps::Light(2u, white) < 0.0f && EvenSteps::Bytes(2u) == 0u && EvenSteps::Bytes(10u) == 8u && EvenSteps::Bytes(24u) == 4u);
	}

	{
		// Which of a game's textures are read sharper behind the standalone's upscaler
		using namespace scene_feed::mip_bias;
		const auto verdict = [](uint32_t filter, uint32_t u, uint32_t v, float most = 1000.0f) { return Classify({ filter, u, v, kAddressWrap, 0u, 0.0f, 0.0f, most }); };
		constexpr uint32_t kTrilinear = kFilterMipLinear | kFilterMagLinear | kFilterMinLinear, kAniso = kTrilinear | kFilterAnisotropic;
		CHECK(verdict(kTrilinear, kAddressWrap, kAddressWrap) == Verdict::eBias && verdict(kTrilinear, kAddressClamp, kAddressMirror) == Verdict::eBias);
		CHECK(verdict(kTrilinear, kAddressClamp, kAddressClamp) == Verdict::eClamped && verdict(kTrilinear, kAddressBorder, kAddressClamp) == Verdict::eClamped); // a pass's
		CHECK(verdict(kAniso, kAddressWrap, kAddressWrap) == Verdict::eBias && verdict(kAniso, kAddressClamp, kAddressClamp) == Verdict::eBias); // a decal's or a leaf's
		CHECK(verdict(kAniso, kAddressClamp, kAddressClamp, 0.0f) == Verdict::eNoMips && verdict(kAniso | 1u << kFilterReductionShift, kAddressClamp, kAddressClamp) == Verdict::eComparison);
		CHECK(verdict(0u, kAddressWrap, kAddressWrap) == Verdict::ePoint);
	}

	{
		// What of the game's the denoiser of ray reconstruction gets
		using namespace rr;
		const Guides all{ true, true, true }, none{}, reflections{ true, false, false };
		const auto is = [](const Chosen& c, bool s, bool d, bool b, bool e, bool r) { return c.specularHit == s && c.diffuseHit == d && c.beforeParticles == b && c.estimated == e && c.fromReflections == r; };
		CHECK(is(Choose({}, all, false), true, true, true, false, false) && is(Choose({}, none, false), false, false, false, false, false));
		CHECK(GuidesMislead(L"cyberpunk2077.exe") && !GuidesMislead(L"witcher3.exe"));
		CHECK(is(Choose({}, { true, false, true }, true), false, false, false, false, false)); // Cyberpunk 2077 by itself
		CHECK(is(Choose({ 2, 0, 1 }, { true, false, true }, true), false, false, true, true, false)); // its zeros aren't what the estimate goes by
		CHECK(is(Choose({ 1, 1, 2 }, all, false), false, false, false, false, false));
		CHECK(is(Choose({ 2, 0, 0 }, all, false), true, true, true, false, false)); // the game's own is better than an estimate
		CHECK(is(Choose({ 2, 0, 0 }, reflections, false), true, false, false, true, true) && is(Choose({ 2, 1, 0 }, reflections, false), false, false, false, true, false));
	}

	{
		// A frame that is only the real one again: which of the caller's buffers get a word, and what a caller may have put there
		char a = 0, b = 0;
		skip_hint::Marked marks;
		CHECK(!marks.Needs(nullptr, true) && !marks.Needs(&a, false));
		CHECK(marks.Needs(&a, true) && marks.Needs(&a, true) && !marks.Needs(&b, false));
		CHECK(marks.Needs(&a, false) && !marks.Needs(&a, false)); // a 0 once, and then nothing again
		std::array<char, 40> many{};
		for (char& c : many) CHECK(marks.Needs(&c, true));
		uint32_t known = 0u;
		for (char& c : many) known += marks.Needs(&c, false) ? 1u : 0u;
		CHECK(known == 32u); // as many as it can tell apart

		struct Given final : NGXParameter
		{
			void* at = nullptr;
			bool isNumber = false;
			unsigned number = 0u;
			void Set(const char*, unsigned long long) override {}
			void Set(const char*, float) override {}
			void Set(const char*, double) override {}
			void Set(const char*, unsigned int) override {}
			void Set(const char*, int) override {}
			void Set(const char*, ID3D11Resource*) override {}
			void Set(const char*, ID3D12Resource*) override {}
			void Set(const char*, void*) override {}
			NGXResult Get(const char*, unsigned long long*) const override { return NGX_FAIL; }
			NGXResult Get(const char*, float*) const override { return NGX_FAIL; }
			NGXResult Get(const char*, double*) const override { return NGX_FAIL; }
			NGXResult Get(const char*, unsigned int* v) const override
			{
				*v = isNumber ? number : static_cast<unsigned>(reinterpret_cast<uintptr_t>(at)); // the worst that a caller's own table can do
				return NGX_SUCCESS;
			}
			NGXResult Get(const char*, int*) const override { return NGX_FAIL; }
			NGXResult Get(const char*, ID3D11Resource**) const override { return NGX_FAIL; }
			NGXResult Get(const char*, ID3D12Resource** v) const override { *v = static_cast<ID3D12Resource*>(at); return NGX_SUCCESS; }
			NGXResult Get(const char*, void** v) const override { *v = at; return NGX_SUCCESS; }
			void Reset() override {}
		} given;
		CHECK(!skip_hint::Of<void>(given).buffer && !skip_hint::Of<void>(given).off);
		given.at = &marks; // an address isn't a number that says "off"
		CHECK(skip_hint::Of<void>(given).buffer == &marks && !skip_hint::Of<void>(given).off);
		CHECK(skip_hint::Of<ID3D12Resource>(given).buffer != nullptr && !skip_hint::Of<ID3D12Resource>(given).off);
		given.at = reinterpret_cast<void*>(uintptr_t(1)); // a number, read as an address
		CHECK(!skip_hint::Of<void>(given).buffer && skip_hint::Of<void>(given).off);
		given.at = nullptr;
		given.isNumber = true;
		given.number = 1u;
		CHECK(!skip_hint::Of<void>(given).buffer && skip_hint::Of<void>(given).off);
	}

	{
		// What a game says of its menus and films (GamePause.h)
		using game_pause::News;
		const auto run = [](game_pause::Watch& w, uint32_t frames, bool gone, bool wanted = true) {
			News last = News::None;
			for (uint32_t i = 0u; i < frames; ++i)
				if (const News n = w.Next(wanted, gone); n != News::None) last = n;
			return last;
		};
		game_pause::Watch w;
		CHECK(run(w, 29u, false) == News::None && run(w, 5u, true) == News::None && !w.paused); // not shown for long enough
		CHECK(run(w, 30u, false) == News::None && run(w, 1u, true) == News::None && !w.paused); // one frame alone is no menu
		CHECK(run(w, 1u, false) == News::None && run(w, 1u, true) == News::None && !w.paused && run(w, 1u, true) == News::Paused && w.paused);
		CHECK(run(w, 5000u, true) == News::None && w.paused); // a menu as long as it takes
		CHECK(run(w, 1u, false) == News::Resumed && !w.paused); // at once
		CHECK(run(w, 10u, false) == News::None && run(w, 10u, true) == News::None && !w.paused); // it comes and goes: not gone by
		CHECK(run(w, 30u, false) == News::None && run(w, 2u, true) == News::Paused);
		CHECK(run(w, 1u, true, false) == News::None && !w.paused); // the setting turned off in the menu
		CHECK(run(w, 100u, true, true) == News::None && !w.paused); // and on again: from the next menu on
		for (uint32_t i = 0u; i < 300u; ++i) CHECK(w.Next(true, i % 3u != 0u) == News::None && !w.paused); // every third frame only
		game_pause::Watch always;
		CHECK(run(always, 599u, true) == News::None && run(always, 1u, true) == News::NotGoneBy && run(always, 5000u, true) == News::None && !always.paused);
		CHECK(run(always, 30u, false) == News::None && run(always, 2u, true) == News::Paused); // once it shows its own, its word counts
		for (const News n : { News::Paused, News::Resumed, News::NotGoneBy }) CHECK(game_pause::Say(n) != nullptr);
		CHECK(game_pause::Say(News::None) == nullptr);
	}

	{
		// How large a game's pictures are for ray reconstruction (rr/RrSizes.h)
		using namespace rr;
		const Said usual = SizesOf(2258u, 1270u, 3840u, 2160u), turned = SizesOf(3840u, 2160u, 1920u, 1080u), same = SizesOf(1920u, 1080u, 1920u, 1080u);
		CHECK((usual.drawn == Size{ 2258u, 1270u }) && (usual.out == Size{ 3840u, 2160u }) && !usual.turned && CanBe(usual));
		CHECK((turned.drawn == Size{ 1920u, 1080u }) && (turned.out == Size{ 3840u, 2160u }) && turned.turned && CanBe(turned));
		CHECK((same.drawn == same.out) && !same.turned && CanBe(same));
		CHECK(!CanBe(SizesOf(1920u, 1080u, 0u, 0u)) && !CanBe(SizesOf(4u, 1080u, 3840u, 2160u)) && !CanBe(SizesOf(1920u, 1080u, 16385u, 2160u)) && !CanBe(SizesOf(0u, 0u, 0u, 0u)));

		// Crimson Desert: 14 and 10 more than it said. It gets those and no more
		Size taken;
		Room room{ usual.drawn };
		CHECK(room.Takes(usual.drawn) && Take({ 2272u, 1280u }, usual.out, taken) && (taken == Size{ 2272u, 1280u }) && !room.Takes(taken));
		CHECK((room.Grow(taken, usual.out) == Size{ 2272u, 1280u }) && room.Takes(taken) && room.Takes({ 1u, 1u }) && !room.Takes({ 2273u, 1280u }) && !room.Takes({ 2272u, 1281u }));
		// A resolution that goes on rising: a quarter more each time, never more than the output, and a smaller one takes nothing away
		CHECK((room.Grow({ 2400u, 1200u }, usual.out) == Size{ 3000u, 1280u }) && (room.Grow({ 3200u, 1800u }, usual.out) == Size{ 3840u, 2160u }) && room.grown == 3u);
		{
			Room rising{ { 960u, 540u } };
			for (uint32_t w = 960u; w <= 3840u; w += 16u)
				if (const Size s{ w, w * 9u / 16u }; !rising.Takes(s))
					rising.Grow(s, usual.out);
			CHECK(rising.Takes(usual.out) && rising.grown <= 8u && (rising.has == usual.out));
		}
		// Whole blocks in the output's own size: 1088 lines for 1080. What is beside the output is left out. Far more than the output isn't a picture for it
		CHECK(Take({ 1920u, 1088u }, same.out, taken) && (taken == same.out) && Take({ 1951u, 1111u }, same.out, taken) && (taken == same.out));
		CHECK(!Take({ 1952u, 1080u }, same.out, taken) && !Take({ 1920u, 1112u }, same.out, taken) && !Take({ 3840u, 2160u }, same.out, taken));
		CHECK(Take({ 1280u, 720u }, same.out, taken) && (taken == Size{ 1280u, 720u }));
	}

	{
		// When the graphics card is done with what ray reconstruction recorded in a Vulkan game (rr/VkRecordings.h). Events are numbers here, and set holds
		// those that the graphics card has been at
		using namespace rr;
		std::set<int> set;
		std::vector<int> over;
		int made = 0;
		const int lists[8]{};
		const auto isSet = [&](int e) { return set.contains(e); };
		const auto tell = [&](const void* of) { over.push_back(static_cast<int>(static_cast<const int*>(of) - lists)); };
		const auto record = [&](Recordings<int>& r, int list) {
			int e = r.Take();
			if (!e)
				e = ++made;
			set.erase(e);
			r.Add(lists + list, e);
			return e;
		};
		// Three pictures ahead of the graphics card, in command buffers that take turns
		{
			Recordings<int> r;
			std::vector<int> events;
			for (int i = 0; i < 60; ++i)
			{
				if (i >= 3)
					set.insert(events[static_cast<size_t>(i) - 3u]);
				r.Next(lists + i % 4, isSet, tell);
				events.push_back(record(r, i % 4));
				CHECK(r.Count() <= 4u);
			}
			CHECK(over.size() == 57u && made <= 5); // each once, and its event is used again
			for (size_t i = 0u; i < over.size(); ++i)
				CHECK(over[i] == static_cast<int>(i % 4u));
			CHECK(r.Clear().size() == static_cast<size_t>(made) && r.Count() == 0u);
		}
		// Nothing is over before the graphics card has been there, and a few pictures after it: what else is in that command buffer is then done as well
		{
			Recordings<int> r;
			over.clear();
			set.clear();
			r.Next(lists, isSet, tell);
			const int e = record(r, 0);
			for (int i = 1; i <= 5; ++i)
			{
				r.Next(lists + i, isSet, tell);
				record(r, i);
			}
			CHECK(over.empty());
			set.insert(e);
			r.Next(lists + 6, isSet, tell);
			CHECK((over == std::vector<int>{ 0 }) && r.Count() == 5u);
			// Two pictures in one command buffer: it is over with the second one
			over.clear();
			const int first = record(r, 7);
			const int second = record(r, 7);
			set.insert(first);
			for (int i = 0; i < 4; ++i)
				r.Next(lists + 6, isSet, tell);
			CHECK(over.empty());
			set.insert(second);
			r.Next(lists + 6, isSet, tell);
			CHECK((over == std::vector<int>{ 7 }));
			// Recorded into once more: whatever was in it ran, if any of it did
			over.clear();
			const int third = record(r, 7);
			record(r, 7);
			set.insert(third);
			r.Next(lists + 7, isSet, tell);
			CHECK((over == std::vector<int>{ 7 }));
		}
		// A command buffer that is never handed in
		{
			Recordings<int> r;
			over.clear();
			set.clear();
			r.Next(lists, isSet, tell);
			record(r, 0);
			for (uint64_t i = 1u; i < Recordings<int>::kNever; ++i)
				r.Next(lists + 1, isSet, tell);
			CHECK(over.empty());
			r.Rest(isSet, tell);
			CHECK(over.empty() && r.Count() == 1u);
			r.Next(lists + 1, isSet, tell);
			CHECK((over == std::vector<int>{ 0 }) && r.Count() == 0u);
			// The same one again soon: more can be recorded into it behind the first, and much later it is another use of it
			over.clear();
			record(r, 2);
			for (uint64_t i = 1u; i < Recordings<int>::kAgain; ++i)
				r.Next(lists + 2, isSet, tell);
			CHECK(over.empty());
			r.Next(lists + 2, isSet, tell);
			CHECK((over == std::vector<int>{ 2 }));
			// After the last picture
			over.clear();
			const int ran = record(r, 3);
			record(r, 4);
			set.insert(ran);
			r.Rest(isSet, tell);
			CHECK((over == std::vector<int>{ 3 }) && r.Count() == 1u);
			// No event could be made: by its age alone
			over.clear();
			Recordings<int> old;
			old.Next(lists + 5, isSet, tell);
			old.Add(lists + 5, 0);
			old.Next(lists + 6, isSet, tell);
			old.Next(lists + 6, isSet, tell);
			CHECK(over.empty());
			old.Next(lists + 6, isSet, tell);
			CHECK((over == std::vector<int>{ 5 }) && old.Clear().empty());
		}
		// The queues that a game leaves: an RX 9000 with its four for computing, a game that takes them all, and a card with one in all
		const QueueFamily card[]{ { true, 1u, 1u }, { true, 4u, 1u }, { false, 2u, 0u } }, full[]{ { true, 1u, 1u }, { true, 4u, 4u }, { false, 2u, 0u } }, one[]{ { true, 1u, 1u } };
		CHECK(HasQueueLeft(card) && !HasQueueLeft(full) && !HasQueueLeft(one) && !HasQueueLeft({}));
	}

	{
		// Where a picture's camera comes from (rr/RrCamera.h). The camera is turned by 0.3 about the world's up and is at 4, 1.5, -7
		using namespace rr;
		constexpr float kNone = (std::numeric_limits<float>::max)();
		const auto near_ = [](double a, double b, double by = 1e-5) { return std::abs(a - b) <= by * (std::max)(1.0, std::abs(b)); };
		struct Point { double x, y, z, w; };
		const auto go = [](const Matrix& m, Point p) {
			const double v[4] = { p.x, p.y, p.z, p.w };
			double to[4]{};
			for (size_t c = 0; c < 4u; ++c) for (size_t k = 0; k < 4u; ++k) to[c] += v[k] * m[k * 4u + c];
			return Point{ to[0], to[1], to[2], to[3] };
		};
		const double turn = 0.3, c = std::cos(turn), sn = std::sin(turn);
		const auto camera = [&](bool rightHanded) {
			ToldCamera t;
			const double forward[3] = { sn, 0.0, c }, right[3] = { c, 0.0, -sn };
			for (size_t i = 0; i < 3u; ++i)
			{
				t.forward[i] = static_cast<float>(forward[i]);
				t.right[i] = static_cast<float>(rightHanded ? -right[i] : right[i]); // the same world, whose x goes the other way
			}
			t.up[1] = 1.0f;
			t.place[0] = 4.0f; t.place[1] = 1.5f; t.place[2] = -7.0f;
			t.nearPlane = 0.1f; t.farPlane = 500.0f; t.fov = 1.0f; t.aspect = 1.5f;
			for (float& v : t.viewToClip) v = kNone;
			return t;
		};
		for (const bool rightHanded : { false, true })
			for (const bool inverted : { false, true })
				for (const float farPlane : { 500.0f, 0.0f, kNone, std::numeric_limits<float>::infinity() })
				{
					ToldCamera t = camera(rightHanded);
					t.farPlane = farPlane;
					const double side = rightHanded ? -1.0 : 1.0;
					CHECK(SideOf(t) == side);
					const FoundCamera f = FindCamera(nullptr, nullptr, &t, inverted, 0.0);
					CHECK(f.Whole() && f.view == CameraFrom::Streamline && f.clip == CameraFrom::Angles);
					// 10 in front of it, 2 to its right and 3 above it
					Point world{ 0.0, 0.0, 0.0, 1.0 };
					double* const at[3] = { &world.x, &world.y, &world.z };
					for (size_t i = 0; i < 3u; ++i) *at[i] = double(t.place[i]) + 10.0 * t.forward[i] + 2.0 * t.right[i] + 3.0 * t.up[i];
					const Point v = go(f.worldToView, world);
					CHECK(near_(v.x, 2.0) && near_(v.y, 3.0) && near_(v.z, 10.0 * side) && near_(v.w, 1.0));
					const Point p = go(f.viewToClip, v);
					CHECK(near_(p.w, 10.0) && near_(p.y / p.w, 0.3 / std::tan(0.5)) && near_(p.x / p.w, 0.2 / std::tan(0.5) / 1.5));
					// The depth at the near plane, at the far one and at 10
					const auto depth = [&](double z) { const Point q = go(f.viewToClip, { 0.0, 0.0, z * side, 1.0 }); return q.z / q.w; };
					const bool ends = farPlane == 500.0f;
					CHECK(near_(depth(0.1f), inverted ? 1.0 : 0.0));
					if (ends) CHECK(near_(depth(500.0), inverted ? 0.0 : 1.0));
					const double n = 0.1f, usual = ends ? 500.0 / (500.0 - n) * (1.0 - n / 10.0) : 1.0 - n / 10.0;
					CHECK(near_(depth(10.0), inverted ? (ends ? n / (500.0 - n) * (500.0 / 10.0 - 1.0) : n / 10.0) : usual));
					const Camera seen = CameraOf(f.viewToClip, inverted);
					CHECK(seen.side == float(side) && near_(seen.nearPlane, 0.1f, 1e-4) && near_(seen.verticalFov, 1.0) && near_(seen.farPlane, ends ? 500.0 : 1.0e5, 1e-3));
				}
		{
			// What it says as a projection counts more than the angles, and a game's own matrices more than either
			ToldCamera t = camera(true);
			const float lens[16] = { 1.25f, 0, 0, 0, 0, 2.0f, 0, 0, 0, 0, 0, -1.0f, 0, 0, 0.25f, 0 };
			std::copy(std::begin(lens), std::end(lens), t.viewToClip);
			FoundCamera f = FindCamera(nullptr, nullptr, &t, true, 0.0);
			CHECK(f.clip == CameraFrom::Streamline && f.viewToClip == ToMatrix(lens) && f.view == CameraFrom::Streamline && f.worldToView[14] != 0.0);
			float own[16] = { 1.5f, 0, 0, 0, 0, 3.0f, 0, 0, 0, 0, 0, 1.0f, 0, 0, 0.5f, 0 }, place[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1 };
			CHECK(IsEnough(place, own));
			f = FindCamera(place, own, &t, true, 0.0);
			CHECK(f.view == CameraFrom::Game && f.clip == CameraFrom::Game && f.viewToClip == ToMatrix(own) && f.worldToView == ToMatrix(place));
			// Only one of the two. Its z goes to the side that the game's own projection looks to
			CHECK(!IsEnough(nullptr, own) && !IsEnough(place, nullptr));
			f = FindCamera(nullptr, own, &t, true, 0.0);
			CHECK(f.clip == CameraFrom::Game && f.view == CameraFrom::Streamline);
			CHECK(near_(f.worldToView[2], t.forward[0]) && near_(f.worldToView[10], t.forward[2]));
			f = FindCamera(place, nullptr, &t, true, 0.0);
			CHECK(f.view == CameraFrom::Game && f.clip == CameraFrom::Streamline);
			// Streamline's "not given", a number that is none, all 0, and one that can't be turned round
			for (const float bad : { kNone, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 0.0f })
			{
				float m[16];
				std::fill(std::begin(m), std::end(m), bad);
				CHECK(!IsEnough(place, m) && !IsEnough(m, own));
				f = FindCamera(m, m, &t, true, 0.0);
				CHECK(f.view == CameraFrom::Streamline && f.clip == CameraFrom::Streamline);
				f = FindCamera(m, m, nullptr, true, 0.0);
				CHECK(f.view == CameraFrom::Nowhere && f.clip == CameraFrom::Nowhere && f.viewToClip == Matrix{} && f.worldToView == Matrix{});
				std::copy(std::begin(m), std::end(m), t.viewToClip);
				f = FindCamera(nullptr, nullptr, &t, true, 0.0);
				CHECK(f.view == CameraFrom::Streamline && f.clip == CameraFrom::Angles && near_(f.viewToClip[11], -1.0));
				std::copy(std::begin(lens), std::end(lens), t.viewToClip);
			}
			// An identity matrix is no projection, but it was handed on before, and is where nothing else is there
			const float same[16] = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
			CHECK(!IsEnough(place, same) && FindCamera(place, same, &t, true, 0.0).clip == CameraFrom::Streamline && FindCamera(place, same, nullptr, true, 0.0).clip == CameraFrom::Game);
		}
		{
			ToldCamera t = camera(false);
			t.fov = 57.29578f; // in degrees
			t.aspect = kNone;
			std::swap(t.nearPlane, t.farPlane);
			FoundCamera f = FindCamera(nullptr, nullptr, &t, true, 2.0);
			const Camera seen = CameraOf(f.viewToClip, true);
			CHECK(f.clip == CameraFrom::Angles && near_(f.viewToClip[5] / f.viewToClip[0], 2.0) && near_(seen.verticalFov, 1.0) && near_(seen.nearPlane, 0.1f, 1e-4) && near_(seen.farPlane, 500.0, 1e-3));
			CHECK(FindCamera(nullptr, nullptr, &t, true, 0.0).clip == CameraFrom::Nowhere); // no aspect anywhere
			t.flat = true;
			CHECK(FindCamera(nullptr, nullptr, &t, true, 2.0).clip == CameraFrom::Nowhere);
			t = camera(false);
			t.fov = kNone;
			f = FindCamera(nullptr, nullptr, &t, true, 2.0);
			CHECK(f.clip == CameraFrom::Nowhere && f.view == CameraFrom::Streamline);
			std::fill(std::begin(t.up), std::end(t.up), 0.0f); // directions that are none
			CHECK(SideOf(t) == 0.0 && FindCamera(nullptr, nullptr, &t, true, 2.0).view == CameraFrom::Nowhere);
			t = {};
			f = FindCamera(nullptr, nullptr, &t, true, 2.0);
			CHECK(f.view == CameraFrom::Nowhere && f.clip == CameraFrom::Nowhere);
			CameraNews news;
			CHECK(news.Next(f) && !news.Next(f) && !news.Next(f));
			int lines = 0;
			for (int i = 0; i < 100; ++i)
			{
				f.clip = i % 2 ? CameraFrom::Game : CameraFrom::Angles;
				lines += news.Next(f) != nullptr;
			}
			CHECK(lines == 11);
			for (const CameraFrom view : { CameraFrom::Nowhere, CameraFrom::Game, CameraFrom::Streamline })
				for (const CameraFrom clip : { CameraFrom::Nowhere, CameraFrom::Game, CameraFrom::Streamline, CameraFrom::Angles })
				{
					f.view = view;
					f.clip = clip;
					CHECK(Say(f) != nullptr);
				}
		}
	}

	std::printf("%d checks, %d failed\n", checks, failures);
	return failures ? 1 : 0;
}
