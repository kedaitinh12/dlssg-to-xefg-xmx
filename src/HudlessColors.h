// SPDX-License-Identifier: GPL-3.0-or-later
// Cleaner UI where something changes the game's colors after its picture without interface, as ReShade's effects or an HDR mod do: how the
// colors change, learnt from the pixels of a few frames, so that the picture can be compared with the shown one (src/HudlessMatch.cpp). A curve
// for each channel, and over it a cube of what is left, which takes changes of saturation, of tint and of color space. Without D3D12, for
// tests out of the game too (tests/vulkan_runtime/optical_d3d12_test.cpp).
// Valarck's: src/TunedColors.h of xefg-FakeMichau-tuned-by-Valarck, v15, commit 6956bfb, GPL-3.0
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace HudlessColors
{
	constexpr uint32_t Steps = 64, Side = 17, Cells = Side * Side * Side; // of a curve, and of the cube
	constexpr uint32_t Head = 4, CurveWords = Steps * 3, Words = Head + CurveWords + Cells;
	constexpr float Range = 0.25f; // of the cube's values, both ways
	constexpr float MostAround = 0.6f; // of Map::slackAround
	constexpr float MostNoise = 0.0115f; // of Map::noise, for another reason than a film grain, and with one
	constexpr float MostGrain = 0.05f;

	// A pixel of the picture without interface and of the shown one, and how much the first one changes around it. 10 bits for each channel
	struct Sample { uint32_t bare, shown; float around; };

	using Color = std::array<float, 3>;
	inline Color Unpack(uint32_t c) { return { (c & 1023) / 1023.0f, (c >> 10 & 1023) / 1023.0f, (c >> 20 & 1023) / 1023.0f }; }

	// From an image with SDR's primaries to HDR10's, or the other way around, if one has them and the other doesn't. In powers of the colors,
	// which only have to be near what the image has: the curves take the rest
	struct Primaries { float matrix[9]; float power; };
	constexpr Primaries Changes[] = { { { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, 1.0f },
		{ { 0.627404f, 0.329283f, 0.043313f, 0.069097f, 0.919540f, 0.011362f, 0.016391f, 0.088013f, 0.895595f }, 2.2f },
		{ { 1.660491f, -0.587641f, -0.072850f, -0.124550f, 1.132900f, -0.008349f, -0.018151f, -0.100579f, 1.118730f }, 4.0f } };
	inline Color Change(const Color& c, uint32_t change)
	{
		if (!change)
			return c;
		const auto& [m, power] = Changes[change];
		Color linear, out;
		for (uint32_t i = 0; i < 3; i++)
			linear[i] = std::pow(c[i], power);
		for (uint32_t i = 0; i < 3; i++)
			out[i] = std::pow(std::clamp(m[3 * i] * linear[0] + m[3 * i + 1] * linear[1] + m[3 * i + 2] * linear[2], 0.0f, 1.0f), 1.0f / power);
		return out;
	}

	// What the kernel reads. Head: how different a pixel may be and still be the same, where nothing changes around it, and how much more for
	// each bit that it does, and which of Changes comes first
	struct Map
	{
		uint32_t change = 0;
		std::array<std::array<float, Steps + 1>, 3> curves{};
		std::vector<Color> cube = std::vector<Color>(Cells);
		float slack = 0.0f, slackAround = 0.0f;
		float fits = 0.0f;  // of the pixels, how many are as the map says
		float moves = 0.0f; // how much it changes the colors, the mean
		bool varied = false; // there were enough colors to learn from
		float noise = 0.0f; // how different the same thing is where nothing changes around it
		bool over = false;  // the interface was seen over the image: the same color shown over different ones
		bool grain = false; // the noise is a film grain over the shown one (HudGrain.h)

		// Whether it's a change of colors at all. The interface may be a good part of the pixels. With more noise it's also something else, as
		// a dark border would be, and with as much where anything changes as there can be, the image is of a moment before or after
		bool Known() const { return varied && fits >= 0.75f && (noise < MostNoise || grain) && slackAround < MostAround * 0.95f; }
		// The colors are the same ones: the image is of use as it is
		bool Plain() const { return moves < 0.004f && noise < 0.002f && slackAround < 0.1f; }

		// Of the samples, how many are as the map says
		float Fits(const std::vector<Sample>& samples) const
		{
			size_t same = 0;
			for (const auto& sample : samples)
			{
				const Color y = (*this)(Unpack(sample.bare)), seen = Unpack(sample.shown);
				same += (std::max)({ std::abs(y[0] - seen[0]), std::abs(y[1] - seen[1]), std::abs(y[2] - seen[2]) }) < slack + slackAround * sample.around;
			}
			return samples.empty() ? 0.0f : float(same) / samples.size();
		}

		Color operator()(const Color& color) const
		{
			const Color c = Change(color, change);
			Color out{};
			uint32_t at[3]; float part[3];
			for (uint32_t i = 0; i < 3; i++)
			{
				const float x = std::clamp(c[i], 0.0f, 1.0f) * Steps;
				const uint32_t k = (std::min)(uint32_t(x), Steps - 1);
				out[i] = curves[i][k] + (curves[i][k + 1] - curves[i][k]) * (x - k);
				const float y = std::clamp(out[i], 0.0f, 1.0f) * (Side - 1);
				at[i] = (std::min)(uint32_t(y), Side - 2), part[i] = y - at[i];
			}
			for (uint32_t k = 0; k < 8; k++)
			{
				const float w = (k & 1 ? part[0] : 1 - part[0]) * (k & 2 ? part[1] : 1 - part[1]) * (k & 4 ? part[2] : 1 - part[2]);
				const auto& v = cube[at[0] + (k & 1) + Side * (at[1] + (k >> 1 & 1) + Side * (at[2] + (k >> 2)))];
				for (uint32_t i = 0; i < 3; i++)
					out[i] += w * v[i];
			}
			return out;
		}

		// For the kernel: two values of a curve in each word, and 11, 11 and 10 bits of the cube's
		void Pack(uint32_t* words) const
		{
			words[0] = std::bit_cast<uint32_t>(slack), words[1] = std::bit_cast<uint32_t>(slackAround), words[2] = change, words[3] = 0;
			const auto unorm = [](float v) { return uint32_t(std::clamp(v, 0.0f, 1.0f) * 65535.0f + 0.5f); };
			for (uint32_t c = 0; c < 3; c++)
				for (uint32_t k = 0; k < Steps; k++)
					words[Head + c * Steps + k] = unorm(curves[c][k]) | unorm(curves[c][k + 1]) << 16;
			const auto part = [](float v, float most) { return uint32_t(std::clamp(v / Range * 0.5f + 0.5f, 0.0f, 1.0f) * most + 0.5f); };
			for (uint32_t k = 0; k < Cells; k++) // an even number of values, for nothing to be one of them
				words[Head + CurveWords + k] = part(cube[k][0], 2046) | part(cube[k][1], 2046) << 11 | part(cube[k][2], 1022) << 22;
		}
	};

	// The map that the most of the samples agree with: the interface doesn't, and is left out. A few tens of ms: not for a thread that anything
	// waits for. mayHaveGrain: a noise that goes both ways is taken for a film grain
	inline Map Learn(const std::vector<Sample>& samples, bool mayHaveGrain = true)
	{
		const size_t count = samples.size();
		Map map;
		if (count < 1024)
			return map;
		std::vector<Color> bare(count), left(count), shaped(count);
		std::vector<float> weight(count), off(count);
		for (size_t i = 0; i < count; i++)
			bare[i] = Unpack(samples[i].bare), left[i] = Unpack(samples[i].shown);

		// The curves: the median of the shown ones for each of the image's values. Past the darkest and the brightest there are, straight on
		std::vector<float> values;
		std::array<std::vector<uint32_t>, Steps + 1> in;
		bool varied = false;
		const std::vector<Color> own = bare, seen = left;
		const auto curve = [&](uint32_t change) // how many are nearly right with only that
		{
			map.change = change;
			for (size_t i = 0; i < count; i++)
				bare[i] = Change(own[i], change);
			for (uint32_t c = 0; c < 3; c++)
			{
				for (auto& list : in)
					list.clear();
				for (size_t i = 0; i < count; i++)
					in[uint32_t(bare[i][c] * Steps + 0.5f)].push_back(uint32_t(i));
				struct Known { float x, y, weight; uint32_t bins; };
				std::vector<Known> known, steady;
				for (const auto& list : in)
				{
					if (list.size() < 16)
						continue;
					const auto median = [&](const std::vector<Color>& from)
					{
						values.clear();
						for (const uint32_t i : list)
							values.push_back(from[i][c]);
						std::ranges::nth_element(values, values.begin() + values.size() / 2);
						return values[values.size() / 2];
					};
					known.push_back({ median(bare), median(seen), float(list.size()), 1 });
				}
				varied |= known.size() >= 8 && known.back().y - known.front().y > 0.08f; // in what's shown too: it may be a black screen
				// It never goes down: where a few values do, as where most of what has them is the interface, their mean by how many there are
				for (const auto& value : known)
				{
					steady.push_back(value);
					while (steady.size() > 1 && steady[steady.size() - 2].y > steady.back().y)
					{
						const Known last = steady.back();
						steady.pop_back();
						Known& before = steady.back();
						before.y = (before.y * before.weight + last.y * last.weight) / (before.weight + last.weight);
						before.weight += last.weight, before.bins += last.bins;
					}
				}
				size_t at = 0;
				for (const auto& value : steady)
					for (uint32_t i = 0; i < value.bins; i++)
						known[at++].y = value.y;
				for (uint32_t k = 0; k <= Steps; k++)
				{
					const float x = float(k) / Steps;
					float& y = map.curves[c][k];
					if (known.size() < 3)
						y = x;
					else if (x <= known.front().x)
						y = known.front().y * x / (std::max)(known.front().x, 1e-3f);
					else if (x >= known.back().x)
					{
						const Known &end = known.back(), &before = known[known.size() - 1 - (std::max)(known.size() / 6, size_t(1))];
						y = (std::min)(end.y + (end.y - before.y) / (std::max)(end.x - before.x, 1e-3f) * (x - end.x), 1.0f);
					}
					else
					{
						const auto next = std::ranges::upper_bound(known, x, {}, &Known::x), last = next - 1;
						y = last->y + (next->y - last->y) * (x - last->x) / (std::max)(next->x - last->x, 1e-4f);
					}
				}
			}
			size_t right = 0;
			for (size_t i = 0; i < count; i++)
			{
				const Color y = map(own[i]); // the cube is still empty
				right += (std::max)({ std::abs(seen[i][0] - y[0]), std::abs(seen[i][1] - y[1]), std::abs(seen[i][2] - y[2]) }) < 0.012f;
			}
			return right;
		};
		uint32_t best = 0;
		size_t rights = 0;
		for (uint32_t change = 0; change < std::size(Changes); change++)
		{
			if (const size_t right = curve(change); !change || count - right < (count - rights) / 2) // it has to be clear
				best = change, rights = right;
		}
		curve(best);
		size_t nearly = 0;
		for (size_t i = 0; i < count; i++)
		{
			const Color y = shaped[i] = map(own[i]);
			float most = 0.0f;
			for (uint32_t c = 0; c < 3; c++)
				left[i][c] = seen[i][c] - y[c], most = (std::max)(most, std::abs(left[i][c]));
			weight[i] = most < 0.25f ? 1.0f : 0.0f;
			nearly += most < 0.06f;
		}
		// Nothing alike, or hardly any colors to learn from: a loading screen, or another frame's image
		map.fits = float(nearly) / count;
		if (map.fits < 0.4f || !(map.varied = varied))
			return map;

		// The cube by least squares, with a cost on what isn't straight, which also fills it where there are no colors. By conjugate gradients
		struct Place { uint32_t at; float part[3]; };
		std::vector<Place> places(count);
		for (size_t i = 0; i < count; i++)
		{
			uint32_t at[3];
			for (uint32_t c = 0; c < 3; c++)
			{
				const float y = std::clamp(shaped[i][c], 0.0f, 1.0f) * (Side - 1);
				at[c] = (std::min)(uint32_t(y), Side - 2), places[i].part[c] = y - at[c];
			}
			places[i].at = at[0] + Side * (at[1] + Side * at[2]);
		}
		constexpr uint32_t Corner[8] = { 0, 1, Side, Side + 1, Side * Side, Side * Side + 1, Side * Side + Side, Side * Side + Side + 1 };
		const auto parts = [](const Place& p, float* w)
		{
			for (uint32_t k = 0; k < 8; k++)
				w[k] = (k & 1 ? p.part[0] : 1 - p.part[0]) * (k & 2 ? p.part[1] : 1 - p.part[1]) * (k & 4 ? p.part[2] : 1 - p.part[2]);
		};
		// What the samples of each cell of the cube say of its corners, together: a lot less than sample by sample
		struct Cell { uint32_t at; float with[8][8]; };
		std::vector<Cell> cells;
		std::vector<Color> wanted(Cells);
		std::vector<int32_t> cellOf(Cells);
		const auto gather = [&]
		{
			cells.clear();
			std::ranges::fill(wanted, Color{});
			std::ranges::fill(cellOf, -1);
			for (size_t i = 0; i < count; i++)
			{
				if (weight[i] == 0.0f)
					continue;
				int32_t& cell = cellOf[places[i].at];
				if (cell < 0)
					cell = int32_t(cells.size()), cells.push_back({ places[i].at, {} });
				float w[8];
				parts(places[i], w);
				for (uint32_t k = 0; k < 8; k++)
				{
					for (uint32_t l = 0; l < 8; l++)
						cells[cell].with[k][l] += w[k] * w[l];
					for (uint32_t c = 0; c < 3; c++)
						wanted[places[i].at + Corner[k]][c] += w[k] * left[i][c];
				}
			}
		};
		const auto system = [&](const std::vector<Color>& v, std::vector<Color>& out)
		{
			for (uint32_t k = 0; k < Cells; k++)
				for (uint32_t c = 0; c < 3; c++)
					out[k][c] = 1e-4f * v[k][c];
			for (const Cell& cell : cells)
				for (uint32_t k = 0; k < 8; k++)
					for (uint32_t l = 0; l < 8; l++)
						for (uint32_t c = 0; c < 3; c++)
							out[cell.at + Corner[k]][c] += cell.with[k][l] * v[cell.at + Corner[l]][c];
			constexpr float Straight = 0.7f;
			constexpr uint32_t Next[3] = { 1, Side, Side * Side };
			for (uint32_t k = 0; k < Cells; k++)
			{
				const uint32_t at[3] = { k % Side, k / Side % Side, k / Side / Side };
				for (uint32_t a = 0; a < 3; a++)
				{
					if (at[a] + 2 >= Side)
						continue;
					for (uint32_t c = 0; c < 3; c++)
					{
						const float bend = Straight * (v[k][c] - 2 * v[k + Next[a]][c] + v[k + 2 * Next[a]][c]);
						out[k][c] += bend, out[k + Next[a]][c] -= 2 * bend, out[k + 2 * Next[a]][c] += bend;
					}
				}
			}
		};
		const auto dot = [](const std::vector<Color>& a, const std::vector<Color>& b)
		{
			double sum = 0.0;
			for (uint32_t k = 0; k < Cells; k++)
				sum += double(a[k][0]) * b[k][0] + double(a[k][1]) * b[k][1] + double(a[k][2]) * b[k][2];
			return sum;
		};
		std::vector<Color> rest(Cells), way(Cells), step(Cells);
		float middle = 0.0f;
		constexpr float Farthest[] = { 0.12f, 0.06f, 0.036f, 0.022f, 0.013f };
		for (uint32_t round = 0; round < std::size(Farthest); round++)
		{
			gather();
			system(map.cube, step);
			for (uint32_t k = 0; k < Cells; k++)
				for (uint32_t c = 0; c < 3; c++)
					rest[k][c] = wanted[k][c] - step[k][c];
			way = rest;
			double size = dot(rest, rest);
			for (uint32_t turn = 0; turn < 40 && size > 1e-7; turn++)
			{
				system(way, step);
				const float ahead = float(size / (std::max)(dot(way, step), 1e-30));
				for (uint32_t k = 0; k < Cells; k++)
					for (uint32_t c = 0; c < 3; c++)
						map.cube[k][c] += ahead * way[k][c], rest[k][c] -= ahead * step[k][c];
				const double now = dot(rest, rest);
				const float keep = float(now / size);
				size = now;
				for (uint32_t k = 0; k < Cells; k++)
					for (uint32_t c = 0; c < 3; c++)
						way[k][c] = rest[k][c] + keep * way[k][c];
			}
			// What is farther than most of them is the interface, or something else that the colors don't tell
			values.clear();
			for (size_t i = 0; i < count; i++)
			{
				float w[8]; Color sum{};
				parts(places[i], w);
				for (uint32_t k = 0; k < 8; k++)
					for (uint32_t c = 0; c < 3; c++)
						sum[c] += w[k] * map.cube[places[i].at + Corner[k]][c];
				off[i] = (std::max)({ std::abs(left[i][0] - sum[0]), std::abs(left[i][1] - sum[1]), std::abs(left[i][2] - sum[2]) });
				values.push_back(off[i]);
			}
			std::ranges::nth_element(values, values.begin() + count / 2);
			middle = values[count / 2];
			for (size_t i = 0; i < count; i++)
				weight[i] = off[i] < (std::max)({ Farthest[round], 4 * middle, 0.008f }) ? 1.0f : 0.0f;
		}

		// How different the same thing is: where nothing changes around, and with what does, as an effect that sharpens leaves it
		const auto most = [&](float from, float to, float less)
		{
			values.clear();
			for (size_t i = 0; i < count; i++)
				if (samples[i].around >= from && samples[i].around < to)
					values.push_back((std::max)(off[i] - less, 0.0f) / (less > 0.0f ? samples[i].around : 1.0f));
			if (values.size() < 256)
				return 0.0f;
			std::ranges::nth_element(values, values.begin() + values.size() * 3 / 4);
			return values[values.size() * 3 / 4];
		};
		const float flat = map.noise = most(0.0f, 0.02f, 0.0f);
		// A film grain, which the game adds after this image, makes the shown one lighter as often as darker, and hardly ever by far more than it
		// mostly does. What is of another moment does neither
		if (mayHaveGrain && flat >= MostNoise && flat < MostGrain)
		{
			size_t lighter = 0, darker = 0, beyond = 0;
			for (size_t i = 0; i < count; i++)
			{
				if (samples[i].around >= 0.02f || weight[i] == 0.0f)
					continue;
				const Color y = map(own[i]);
				const float by = seen[i][0] - y[0] + seen[i][1] - y[1] + seen[i][2] - y[2];
				(by > 0.0f ? lighter : darker)++;
				beyond += off[i] > 2.5f * flat;
			}
			map.grain = lighter + darker >= 256 && (std::min)(lighter, darker) * 5 >= (lighter + darker) * 2 && beyond * 20 <= lighter + darker;
		}
		map.slack = std::clamp(3.5f * flat, 0.03f, map.grain ? 0.065f : 0.05f);
		map.slackAround = std::clamp(2.5f * most(0.04f, 1.0f, flat), 0.02f, MostAround);
		double moved = 0.0;
		for (size_t i = 0; i < count; i++)
		{
			const Color y = map(own[i]);
			moved += (std::max)({ std::abs(y[0] - own[i][0]), std::abs(y[1] - own[i][1]), std::abs(y[2] - own[i][2]) });
		}
		map.fits = map.Fits(samples), map.moves = float(moved / count);

		// An image that has the interface too also fits, and of no use. There, what the map is wrong about is some colors, and what is shown
		// alike was alike. The interface, over whatever there is behind
		std::vector<std::pair<Color, Color>> others;
		constexpr size_t MostOthers = 2048;
		size_t all = 0, over = 0;
		const auto apart = [](const Color& a, const Color& b) { return (std::max)({ std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2]) }); };
		const auto other = [&](size_t i) { return apart(map(own[i]), seen[i]) >= map.slack + map.slackAround * samples[i].around; };
		for (size_t i = 0; i < count; i++)
			all += other(i);
		for (size_t i = 0, k = 0; i < count; i++)
			if (other(i) && k++ % (all / MostOthers + 1) == 0)
				others.push_back({ own[i], seen[i] });
		for (const auto& [below, shown] : others)
			over += std::ranges::any_of(others, [&](const auto& o) { return apart(o.second, shown) < 0.03f && apart(o.first, below) > 0.1f; });
		map.over = over >= 16 && over * 5 >= others.size() * 2;
		return map;
	}
}
