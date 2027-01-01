#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// For aco_unet_test.cpp: the kernel that does step 11 and the composition (kernels/tail_compose.comp, AcoUNetPolicy.h's ComposePass) on emulator.h, against step 11
// in plain sums and what third_party/delta_fg/DeltaCompositionQuads.hlsl makes of it for XeFG's model 16, in floats. The kernel works in halves and leaves out the
// colors with a very small share, so the colors have to be near, not the same. Its constants are made by the mod's own code of the numbers that XeFG gives.
// After Compose() of Valarck's experiments/aco-win-rdna2/check_overclockers.cpp (GPL-3.0), see NOTICE.md.

float furthest = 0;
double off_total = 0;
uint64_t colors = 0, holes = 0, turns = 0;

struct Variant { bool closer, edge; U turn; };

void Compose(const aco::Chip& chip, U width, U height, const Variant& variant)
{
	const string what = string(chip.name) + " step 11 and the composition of " + to_string(width) + "x" + to_string(height) + (variant.closer ? ", holes" : "") +
		(variant.edge ? ", sharper edge" : "") + (variant.turn ? ", a turn" : "");
	const U W = (width + 1) / 2, H = (height + 1) / 2;
	Buffers b{ {}, mt19937(width * 4 + variant.closer * 2 + variant.edge) };
	b.memory.buffers.reserve(24);
	const ::Shape s = Layers[aco::kLastStep];
	const auto in = Sized(VaIn, (W + 1) / 2, (H + 1) / 2, s.in), skip = Sized(VaSkip, W, H, s.in);
	auto &input = AddTensor(b, in), &skips = AddTensor(b, skip, true), &weights = Add(b, VaWeights, s.out * s.in * 9), &params = Add(b, VaParams, s.out * 8);
	uniform_real_distribution<float> scale(0.5f, 1.5f), bias(-20.0f, 60.0f), unit(0.0f, 1.0f), move(-3.0f, 3.0f);
	for (U i = 0; i < s.out; i++)
	{
		params[i] = bit_cast<U>(scale(b.random) * 60.0f / (5461.0f * sqrt(float(s.in * 9))));
		params[s.out + i] = bit_cast<U>(bias(b.random));
	}

	// The warp's numbers by their places, and the composition's
	U w[51]{}, c[18]{}, cb[64]{};
	const auto number = [&](U i, float v) { w[i] = bit_cast<U>(v); };
	const U cellsX = width * 2 / 3, cellsY = height * 2 / 3, flowX = W / 4 + 2, flowY = H / 4 + 2;
	const float time = 0.4f;
	w[8] = width, w[9] = height, number(10, 1.0f / width), number(11, 1.0f / height), w[12] = cellsX, w[13] = cellsY;
	number(20, 0.7f), number(21, -0.8f), number(22, 0.3f), number(23, -0.4f), number(26, float(width) / cellsX), number(27, float(height) / cellsY);
	w[36] = flowX, w[37] = flowY, w[38] = width, w[39] = height, w[46] = flowX, number(47, 1.3f), number(50, time);
	number(42, 1.0f / width), number(43, 1.0f / height), number(44, 1.0f / width), number(45, 1.0f / height);
	c[12] = width, c[13] = height;
	OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, w, cb, true);
	cb[OpticalD3d12Policy::kTurnAt] = variant.turn, cb[OpticalD3d12Policy::kSharperEdgeAt] = variant.edge;

	constexpr uint64_t VaFlow = 0x3'4560'0000, VaMap0 = 0x5'0000'0000, VaMap1 = 0x5'1000'0008, VaMix = 0x6'0000'0010, VaScale = 0x6'1000'0010, VaBias = 0x6'2000'0010;
	const U stride = OpticalD3d12Policy::OpticalMapStride(cellsX), rows = OpticalD3d12Policy::OpticalMapRows(cellsY);
	auto &flow = Add(b, VaFlow, flowX * flowY * 8), &map0 = Add(b, VaMap0, stride * rows * 4), &map1 = Add(b, VaMap1, stride * rows * 8), &mixing = Add(b, VaMix, 20 * 16),
		&scales = Add(b, VaScale, 80), &biases = Add(b, VaBias, 80);
	const auto bits = [](float v) { return bit_cast<U>(v); };
	for (auto& x : flow) x = bits(move(b.random) / 4.0f);
	for (auto& x : scales) x = bits(scale(b.random) * 6e-5f);
	for (auto& x : biases) x = bits(move(b.random));
	for (auto& x : map0) x = ToHalf16(move(b.random)) | ToHalf16(move(b.random)) << 16;
	for (U i = 0; i < map0.size(); i++)
	{
		const U kind = variant.closer ? b.random() % 4 : 0;
		if (kind == 1) map0[i] = 0x7FFE7FFF, map1[2 * i] = bits(move(b.random)), map1[2 * i + 1] = bits(move(b.random));
		if (kind == 2) map1[2 * i] = map0[i], map0[i] = 0x7FFF7FFF, map1[2 * i + 1] = b.random() % 4;
		holes += kind == 1 || kind == 2;
	}

	const auto image = [&](U x, U y, auto value) { Texture t{ x, y, vector<U>(x * y * 4) }; for (auto& v : t.data) v = value(); Textures.push_back(t); };
	Textures.clear();
	image(W, H, [&] { return 0u; });
	for (U y = 0; y < H; y++) for (U x = 0; x < W; x++) for (U k = 0; k < 4; k++)
		Textures[0].data[(y * W + x) * 4 + k] = skips[((y + 1) * skip.padded + x + 1) * 4 + k];
	image(width, height, [&] { return 0x7F000000u; });
	const auto color = [&] { return bits(float(b.random() % 1024) / 1023.0f); };
	image(width, height, color), image(width, height, color);
	image(cellsX, cellsY, [&] { return bits(FromHalf(ToHalf16(move(b.random)))); });
	image(32, 32, [&] { return bits(unit(b.random)); });

	const auto pass = aco::ComposePass(W, H, in, { VaWeights, weights.size() * 4 }, { VaParams, params.size() * 4 }, cb, { VaFlow, VaMap0, VaMap1, VaMix, VaScale, VaBias });
	Run(chip, pass, b, { { 1, TextureView(0) }, { 2, TextureView(1) }, { 3, TextureView(2) }, { 4, TextureView(3) }, { 5, TextureView(4) }, { 6, TextureView(5) } }, what);

	const ::Tensor rin{ in.width, in.height, in.padded, in.rows, U(in.memory.bytes) }, rout{ W, H, 0, 0, 0 }, rskip{ W, H, skip.padded, skip.rows, U(skip.memory.bytes) };
	Reference r{ s, rin, rout, rskip, input, weights, params, skips, W, H, {} };
	r.Upsample();
	using V2 = array<float, 2>;
	const auto texel = [&](U t, I x, I y, U k) { const auto& i = Textures[t]; return bit_cast<float>(x < 0 || y < 0 || x >= I(i.width) || y >= I(i.height) ? 0u : i.data[(y * i.width + x) * 4 + k]); };
	const auto sample = [&](U t, float u, float v, U k) {
		const auto& i = Textures[t];
		const float x = u * i.width - 0.5f, y = v * i.height - 0.5f, fx = x - floor(x), fy = y - floor(y);
		const auto at = [&](I px, I py) { return texel(t, clamp(px, 0, I(i.width) - 1), clamp(py, 0, I(i.height) - 1), k); };
		const I px = I(floor(x)), py = I(floor(y));
		return lerp(lerp(at(px, py), at(px + 1, py), fx), lerp(at(px, py + 1), at(px + 1, py + 1), fx), fy);
	};
	const V2 size{ 1.0f / width, 1.0f / height }, step{ F(w[26]), F(w[27]) };
	const float back = time / (1.0f - time);
	// DeltaTurn.hlsli
	const auto turned = [&](V2 here, V2 to) -> V2 {
		const auto field = [&](U at, U n) { return I(variant.turn << (32 - at - n)) >> (32 - n); };
		const float tx = field(0, 10) * (0.4f / 511), ty = field(10, 10) * (0.4f / 511), tz = field(20, 6) * 16 * (0.4f / 511);
		const float focal = 0.25f / size[1] * exp2(float(variant.turn >> 26) * (4.5f / 63.0f)), share = 0.5f * back / ((1 + back) * (1 + back));
		const float px = (here[0] - 0.5f / size[0]) / focal, py = (here[1] - 0.5f / size[1]) / focal;
		const V2 own{ focal * (ty * (1 + px * px) - tx * px * py - tz * py), focal * (ty * px * py - tx * (1 + py * py) + tz * px) };
		const V2 next{ (2 * px * ty - py * tx) * to[0] - (px * tx + tz) * to[1], (py * ty + tz) * to[0] + (px * ty - 2 * py * tx) * to[1] };
		const float k = share * clamp(2 * (to[0] * own[0] + to[1] * own[1]) / max(own[0] * own[0] + own[1] * own[1], 1e-6f), 0.0f, 1.0f);
		return { k * next[0], k * next[1] };
	};
	for (U y = 0; y < height; y++)
		for (U x = 0; x < width; x++)
		{
			const U quad = (x & 1) + (y & 1) * 2;
			float weight[5];
			for (U k = 0; k < 5; k++)
			{
				I sum = 0;
				for (U n = 0; n < 16; n++)
					sum += I(int8_t(r.Output(x / 2, y / 2, n))) * I(int8_t(mixing[(quad + 4 * k) * 4 + n / 4] >> (8 * (n % 4))));
				weight[k] = 1.0f / (exp2((F(biases[quad + 4 * k]) + F(scales[quad + 4 * k]) * sum) * -1.44269502162933349609375f) + 1.0f);
			}
			const V2 here{ x + 0.5f, y + 0.5f };
			const I cx = I(floor(size[0] * here[0] * cellsX + F(w[22]))) + 1, cy = I(floor(size[1] * here[1] * cellsY + F(w[23]))) + 1;
			const U at = U(clamp(cy, 0, I(rows) - 1)) * stride + U(clamp(cx, 0, I(stride) - 1)), near = map0[at];
			V2 v{};
			if (near == 0x7FFE7FFF) v = { F(map1[2 * at]), F(map1[2 * at + 1]) };
			else
			{
				const U word = near == 0x7FFF7FFF ? map1[2 * at] : near;
				v = { FromHalf(word & 0xFFFF), FromHalf(word >> 16) };
			}
			if (near == 0x7FFF7FFF)
			{
				const float m1 = max(fabs(size[0] * 2 * (here[0] - step[0] * v[0]) - 1), fabs(size[1] * 2 * (here[1] - step[1] * v[1]) - 1));
				bool projected = true;
				if (!(m1 <= 0.899999f))
				{
					const float e0 = max(fabs(here[0] * 2 * size[0] - 1), fabs(here[1] * 2 * size[1] - 1));
					const float e = clamp((e0 - 0.8f) * 5 + 0.25f, 0.0f, 1.0f) * 0.099000037f;
					projected = 1 - clamp(((-0.9f - e) + m1) / (0.1f - e), 0.0f, 1.0f) >= (variant.edge ? 1.0f / 255.0f : texel(5, x & 31, y & 31, 0));
				}
				if (!projected)
				{
					const auto two = [&](U field) { return I(field >> (2 * map1[2 * at + 1]) & 3); };
					const I nx = clamp(cx - 2 + two(0x188), 0, I(cellsX) - 1), ny = clamp(cy - 2 + two(0x1A0), 0, I(cellsY) - 1);
					v = { F(w[20]) * texel(4, nx, ny, 0), F(w[21]) * texel(4, nx, ny, 1) };
				}
			}
			V2 from = here;
			if (variant.turn)
			{
				const V2 more = turned(here, { -(1 + back) * step[0] * v[0], -(1 + back) * step[1] * v[1] });
				from = { here[0] + more[0], here[1] + more[1] };
				turns += fabs(more[0]) + fabs(more[1]) > 0.01f;
			}
			// The flow: DeltaFlow.hlsli's flowCells and flowMoved
			const float ax = max(float(flowX) / width * here[0] - 0.5f, 0.0f), ay = max(float(flowY) / height * here[1] - 0.5f, 0.0f);
			const U x0 = min(U(ax), flowX - 1), y0 = min(U(ay), flowY - 1), x1 = min(x0 + 1, flowX - 1), y1 = min(y0 + 1, flowY - 1);
			V2 older, newer;
			for (U k = 0; k < 2; k++)
			{
				const auto cell = [&](U px, U py) { return F(flow[(py * flowX + px) * 2 + k]); };
				const float f = lerp(lerp(cell(x0, y0), cell(x1, y0), ax - floor(ax)), lerp(cell(x0, y1), cell(x1, y1), ax - floor(ax)), ay - floor(ay)) *
					(k ? float(height) / flowY : float(width) / flowX);
				older[k] = here[k] - f, newer[k] = here[k] + (1 - time) / time * f;
			}
			if (variant.turn)
			{
				const V2 more = turned(here, { newer[0] - older[0], newer[1] - older[1] });
				for (U k = 0; k < 2; k++) older[k] += more[k], newer[k] += more[k];
			}
			for (U k = 0; k < 3; k++)
			{
				const auto blend = [&](float a, float other, U n) { return (a - other) * weight[n] + other; };
				const float byVectors = blend(sample(2, (from[0] + back * v[0] * step[0]) * size[0], (from[1] + back * v[1] * step[1]) * size[1], k),
					sample(3, (from[0] - step[0] * v[0]) * size[0], (from[1] - step[1] * v[1]) * size[1], k), 0);
				const float byFlow = blend(sample(2, older[0] * size[0], older[1] * size[1], k), sample(3, newer[0] * size[0], newer[1] * size[1], k), 2);
				const float expected = blend(blend(byVectors, byFlow, 1), blend(texel(2, x, y, k), texel(3, x, y, k), 3), 4), is = texel(1, x, y, k), off = fabs(is - expected);
				if (!(off < 5.0f / 1023.0f)) Fail(what + ": " + to_string(is) + " for " + to_string(expected) + " at " + to_string(x) + " " + to_string(y));
				furthest = max(furthest, off), off_total += off, colors++;
			}
			if (texel(1, x, y, 3) != 1.0f) Fail("alpha of " + what);
		}
	runs++;
}

// What ComposePass turns down, and when two pictures are taken for one
void ComposePolicy()
{
	const auto in = Sized(VaIn, 320, 180, 16);
	U w[51]{}, c[18]{}, good[64]{};
	const auto number = [&](U i, float v) { w[i] = bit_cast<U>(v); };
	w[8] = 1280, w[9] = 720, number(10, 1.0f / 1280), number(11, 1.0f / 720), w[12] = 640, w[13] = 360, w[36] = 160, w[37] = 90, w[38] = 1280, w[39] = 720, w[46] = 160;
	c[12] = 1280, c[13] = 720;
	OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, w, good, true);
	const aco::ComposeMemory m{ 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000 };
	const aco::Memory p{ 0x7000, 64 };
	const auto valid = [&](U at, U value, const aco::ComposeMemory& memory, U W = 640) {
		U other[64];
		copy_n(good, 64, other);
		other[at] = value;
		return aco::ComposePass(W, 360, in, p, p, other, memory).Valid();
	};
	const auto pass = aco::ComposePass(640, 360, in, p, p, good, m);
	Expect(pass.Valid() && pass.x == 40 && pass.y == 45 && pass.used == aco::kComposeWords, "the composition's pass");
	Expect(!valid(14, 4, m) && !valid(15, 1, m) && !valid(6, 1, m) && !valid(8, 8, m) && !valid(12, 1920, m) && !valid(48, 0, m) && !valid(30, 192, m), "a composition of another kind");
	Expect(!valid(0, 0, m, 768), "a network of another size");
	Expect(!valid(0, 0, { 0, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000 }) && !valid(0, 0, { 0x1000, 0x2000, 0x3000, 0x4004, 0x5000, 0x6000 }), "a buffer that isn't there");

	mt19937 random(7);
	vector<U> a(4096), near, far;
	for (const bool ten : { true, false })
	{
		for (auto& x : a) x = ten ? (random() % 1000) | (random() % 1000) << 10 | (random() % 1000) << 20 : (random() % 250) | (random() % 250) << 8 | (random() % 250) << 16;
		near = far = a;
		for (auto& x : near) x++;
		for (U i = 0; i < 40; i++) far[i * 100] ^= ten ? 0x80 : 0x40;
		const auto same = aco::Alike(a.data(), near.data(), a.size(), ten), other = aco::Alike(a.data(), far.data(), a.size(), ten);
		Expect(same.Fine() && same.Says() && same.furthest >= 1 && same.furthest <= 5, "pictures that are alike");
		Expect(!other.Fine() && other.apart == 40, "pictures that aren't");
	}
	fill(a.begin(), a.end(), 0u);
	Expect(aco::Alike(a.data(), a.data(), a.size(), true).Fine() && !aco::Alike(a.data(), a.data(), a.size(), true).Says(), "an empty picture says nothing");
}
