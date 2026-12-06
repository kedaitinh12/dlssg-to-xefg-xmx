#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform parser for graph_*.tsv -> real layer output shapes and
// formatter for layer_bench_<arch>.tsv (v17r55).
// Pulls in cuda_layers.h (kLayers), so Linux builds need tests/vulkan_runtime/stubs for <Windows.h>.

#include "../Cuda/cuda_layers.h"
#include "DispatchGraphPolicy.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xefg_layer_bench
{

struct LayerShape
{
	uint32_t outW{ 0 };
	uint32_t outH{ 0 };
	uint32_t outZ{ 0 };
	uint32_t gx{ 0 };
	uint32_t gy{ 0 };
	uint32_t gz{ 0 };
};

struct GraphShapes
{
	std::string resLabel;
	std::map<std::string, LayerShape> byProgram;
};

struct BenchRow
{
	std::string layer;
	std::string res;
	std::string variant;
	double p50Us{ 0.0 };
	double p90Us{ 0.0 };
	double ratioVsDefault{ 1.0 };
	bool exact{ false };
};

inline const xefg_cuda::Layer* FindLayerByProgram(std::string_view program) noexcept
{
	for (const auto& l : xefg_cuda::kLayers)
	{
		if (l.info.program && program == l.info.program)
			return &l;
	}
	return nullptr;
}

inline std::string ExtractResLabelFromText(std::string_view text)
{
	// Scans for "<digits>x<digits>" (e.g. "2560x1440") in header comment or filename.
	for (size_t i = 0; i < text.size(); ++i)
	{
		if (text[i] < '0' || text[i] > '9')
			continue;
		size_t j = i;
		while (j < text.size() && text[j] >= '0' && text[j] <= '9')
			++j;
		if (j < text.size() && (text[j] == 'x' || text[j] == 'X') && j + 1 < text.size() &&
		    text[j + 1] >= '0' && text[j + 1] <= '9')
		{
			size_t k = j + 1;
			while (k < text.size() && text[k] >= '0' && text[k] <= '9')
				++k;
			const uint32_t w = static_cast<uint32_t>(std::strtoul(std::string(text.substr(i, j - i)).c_str(), nullptr, 10));
			const uint32_t h = static_cast<uint32_t>(std::strtoul(std::string(text.substr(j + 1, k - j - 1)).c_str(), nullptr, 10));
			if (w >= 320u && h >= 180u && w <= 16384u && h <= 16384u)
				return std::to_string(w) + "x" + std::to_string(h);
		}
		i = j;
	}
	return {};
}

// Parses a FormatDispatchGraphTsv file and maps each recognized kLayers program to its real output shape:
//   outW = gx * layer.intelW, outH = gy * layer.intelH, outZ = gz.
// If a layer dispatches multiple times in one Execute, keeps the largest pixel area (outW * outH).
inline GraphShapes ParseGraphTsvShapes(const std::string& tsvContent, const std::string& fallbackResLabel = "custom")
{
	GraphShapes out{};
	std::istringstream iss(tsvContent);
	std::string line;
	bool inBody = false;

	while (std::getline(iss, line))
	{
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		if (line.empty())
		{
			if (inBody)
				break; // Stop before # SUMMARY / # PRODUCER_CONSUMER_EDGES
			continue;
		}
		if (line[0] == '#')
		{
			if (out.resLabel.empty())
				out.resLabel = ExtractResLabelFromText(line);
			continue;
		}
		if (!inBody)
		{
			if (line.rfind("idx\t", 0) == 0)
				inBody = true;
			continue;
		}

		// Columns: idx(0) name(1) group(2) mode(3) gx(4) gy(5) gz(6) ...
		std::vector<std::string> cols;
		size_t start = 0;
		while (start <= line.size() && cols.size() < 7u)
		{
			const size_t tab = line.find('\t', start);
			if (tab == std::string::npos)
			{
				cols.push_back(line.substr(start));
				break;
			}
			cols.push_back(line.substr(start, tab - start));
			start = tab + 1;
		}
		if (cols.size() < 7u)
			continue;

		const auto* layer = FindLayerByProgram(cols[1]);
		if (!layer)
			continue;

		const uint32_t gx = static_cast<uint32_t>(std::strtoul(cols[4].c_str(), nullptr, 10));
		const uint32_t gy = static_cast<uint32_t>(std::strtoul(cols[5].c_str(), nullptr, 10));
		const uint32_t gz = static_cast<uint32_t>(std::strtoul(cols[6].c_str(), nullptr, 10));
		if (gx == 0u || gy == 0u || gz == 0u)
			continue;

		LayerShape sh{};
		sh.gx = gx;
		sh.gy = gy;
		sh.gz = gz;
		sh.outW = gx * static_cast<uint32_t>(layer->intelW);
		sh.outH = gy * static_cast<uint32_t>(layer->intelH);
		sh.outZ = gz;

		auto it = out.byProgram.find(cols[1]);
		if (it == out.byProgram.end() ||
		    (uint64_t(sh.outW) * sh.outH > uint64_t(it->second.outW) * it->second.outH))
		{
			out.byProgram[cols[1]] = sh;
		}
	}

	if (out.resLabel.empty())
		out.resLabel = fallbackResLabel.empty() ? "custom" : fallbackResLabel;
	return out;
}

inline std::string FormatLayerBenchTsv(const std::vector<BenchRow>& rows, const std::string& headerComment = {})
{
	std::string out;
	out.reserve(rows.size() * 96u + 256u);
	if (!headerComment.empty())
	{
		out += "# ";
		out += headerComment;
		out += "\n";
	}
	out += "layer\tres\tvariant\tp50_us\tp90_us\tratio_vs_default\texact\n";
	for (const auto& r : rows)
	{
		char buf[256]{};
		std::snprintf(buf, sizeof(buf), "%s\t%s\t%s\t%.3f\t%.3f\t%.4f\t%s\n",
			r.layer.c_str(), r.res.c_str(), r.variant.c_str(),
			r.p50Us, r.p90Us, r.ratioVsDefault, r.exact ? "EXACT" : "MISMATCH");
		out += buf;
	}
	return out;
}

} // namespace xefg_layer_bench
