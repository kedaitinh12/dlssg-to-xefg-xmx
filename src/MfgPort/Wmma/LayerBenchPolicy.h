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
#include <span>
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

// ---- v17r58o (Part C): Real-shape stock vs native verification policy ----

enum class VerifyDataMode : uint8_t
{
	Random   = 0,
	Saturate = 1,
	Edge     = 2,
};

inline constexpr const char* VerifyDataModeName(VerifyDataMode m) noexcept
{
	switch (m)
	{
	case VerifyDataMode::Random:   return "random";
	case VerifyDataMode::Saturate: return "saturate";
	case VerifyDataMode::Edge:     return "edge";
	default: return "unknown";
	}
}

inline bool ParseVerifyDataMode(std::string_view sv, VerifyDataMode& out) noexcept
{
	if (sv == "random")   { out = VerifyDataMode::Random; return true; }
	if (sv == "saturate") { out = VerifyDataMode::Saturate; return true; }
	if (sv == "edge")     { out = VerifyDataMode::Edge; return true; }
	return false;
}

struct GraphBindingSpec
{
	uint32_t tableParam{ 0 };
	uint32_t slotIndex{ 0 };
	bool isUav{ false };
	uint32_t w{ 0 };
	uint32_t h{ 0 };
	uint32_t fmt{ 0 };
	bool isBuffer{ false }; // true when h == 1 && fmt == 0 (Nx1, fmt=0 -> structured buffer stride 16B)

	bool operator==(const GraphBindingSpec& o) const noexcept
	{
		return tableParam == o.tableParam && slotIndex == o.slotIndex && isUav == o.isUav &&
		       w == o.w && h == o.h && fmt == o.fmt && isBuffer == o.isBuffer;
	}
};

struct GraphDispatchVerifyCase
{
	std::string program;
	uint8_t layer1Based{ 0 };
	uint32_t gx{ 0 };
	uint32_t gy{ 0 };
	uint32_t gz{ 0 };
	std::vector<uint32_t> rootConsts;
	std::vector<GraphBindingSpec> bindings;
	uint32_t inW{ 0 };
	uint32_t inH{ 0 };
	uint32_t skipW{ 0 };
	uint32_t skipH{ 0 };
	uint32_t outW{ 0 };
	uint32_t outH{ 0 };
};

// Parses a resource slot token like "p0[0]=0x1234(debug_name,320x180,fmt=10)" -> (tableParam, slotIndex, w, h, fmt).
inline bool ParseResourceSlotToken(std::string_view tok, uint32_t& tableParam, uint32_t& slotIndex,
                                   uint32_t& w, uint32_t& h, uint32_t& fmt) noexcept
{
	if (tok.size() < 8u || tok[0] != 'p')
		return false;
	const size_t lb = tok.find('[');
	const size_t rb = tok.find(']');
	if (lb == std::string_view::npos || rb == std::string_view::npos || rb <= lb + 1u)
		return false;
	tableParam = static_cast<uint32_t>(std::strtoul(std::string(tok.substr(1, lb - 1)).c_str(), nullptr, 10));
	slotIndex = static_cast<uint32_t>(std::strtoul(std::string(tok.substr(lb + 1, rb - lb - 1)).c_str(), nullptr, 10));

	const size_t fmtPos = tok.rfind(",fmt=");
	if (fmtPos == std::string_view::npos)
		return false;
	const std::string_view fmtTail = tok.substr(fmtPos + 5u);
	char* fmtEnd = nullptr;
	const std::string fmtStr(fmtTail);
	fmt = static_cast<uint32_t>(std::strtoul(fmtStr.c_str(), &fmtEnd, 10));
	if (fmtEnd == fmtStr.c_str())
		return false;

	const size_t dimComma = tok.rfind(',', fmtPos - 1u);
	if (dimComma == std::string_view::npos)
		return false;
	const std::string_view dimSv = tok.substr(dimComma + 1u, fmtPos - dimComma - 1u);
	const size_t xPos = dimSv.find('x');
	if (xPos == std::string_view::npos || xPos == 0u || xPos + 1u >= dimSv.size())
		return false;
	w = static_cast<uint32_t>(std::strtoul(std::string(dimSv.substr(0, xPos)).c_str(), nullptr, 10));
	h = static_cast<uint32_t>(std::strtoul(std::string(dimSv.substr(xPos + 1u)).c_str(), nullptr, 10));
	return w > 0u && h > 0u;
}

inline void ParseTableBindings(std::string_view col, bool isUav, std::vector<GraphBindingSpec>& out)
{
	if (col.empty() || col == "-")
		return;
	size_t pos = 0;
	while (pos <= col.size())
	{
		const size_t semi = col.find(';', pos);
		const std::string_view tok = (semi == std::string_view::npos) ? col.substr(pos) : col.substr(pos, semi - pos);
		GraphBindingSpec b{};
		if (ParseResourceSlotToken(tok, b.tableParam, b.slotIndex, b.w, b.h, b.fmt))
		{
			b.isUav = isUav;
			b.isBuffer = (b.h == 1u && b.fmt == 0u);
			out.push_back(b);
		}
		if (semi == std::string_view::npos)
			break;
		pos = semi + 1u;
	}
}

inline void ExtractTableSlotDims(std::string_view col, uint32_t targetTable, uint32_t targetSlot,
                                 uint32_t& wOut, uint32_t& hOut) noexcept
{
	if (col.empty() || col == "-")
		return;
	size_t pos = 0;
	while (pos <= col.size())
	{
		const size_t semi = col.find(';', pos);
		const std::string_view tok = (semi == std::string_view::npos) ? col.substr(pos) : col.substr(pos, semi - pos);
		uint32_t tp = 0, sl = 0, w = 0, h = 0, fmt = 0;
		if (ParseResourceSlotToken(tok, tp, sl, w, h, fmt) && tp == targetTable && sl == targetSlot)
		{
			wOut = w;
			hOut = h;
			return;
		}
		if (semi == std::string_view::npos)
			break;
		pos = semi + 1u;
	}
}

// Parses a FormatDispatchGraphTsv file into deduplicated real-shape dispatch verify cases
// (exact stock gx/gy/gz, root constants, and real SRV/UAV bindings from pX[k] tokens).
inline std::vector<GraphDispatchVerifyCase> ParseGraphVerifyCases(const std::string& tsvContent)
{
	std::vector<GraphDispatchVerifyCase> cases;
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
				break;
			continue;
		}
		if (line[0] == '#')
			continue;
		if (!inBody)
		{
			if (line.rfind("idx\t", 0) == 0)
				inBody = true;
			continue;
		}

		// Columns: idx(0) name(1) group(2) mode(3) gx(4) gy(5) gz(6) barriers(7) ticks(8) us(9) p90(10) root_consts(11) srv(12) uav(13) ...
		std::vector<std::string> cols;
		size_t start = 0;
		while (start <= line.size())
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
		if (cols.size() < 14u)
			continue;

		uint8_t layer1Based = 0;
		const xefg_cuda::Layer* layer = nullptr;
		for (size_t i = 0; i < std::size(xefg_cuda::kLayers); ++i)
		{
			if (xefg_cuda::kLayers[i].info.program && cols[1] == xefg_cuda::kLayers[i].info.program)
			{
				layer = &xefg_cuda::kLayers[i];
				layer1Based = static_cast<uint8_t>(i + 1u);
				break;
			}
		}
		if (!layer)
			continue;

		GraphDispatchVerifyCase c{};
		c.program = cols[1];
		c.layer1Based = layer1Based;
		c.gx = static_cast<uint32_t>(std::strtoul(cols[4].c_str(), nullptr, 10));
		c.gy = static_cast<uint32_t>(std::strtoul(cols[5].c_str(), nullptr, 10));
		c.gz = static_cast<uint32_t>(std::strtoul(cols[6].c_str(), nullptr, 10));
		if (c.gx == 0u || c.gy == 0u || c.gz == 0u)
			continue;

		if (cols[11] != "-")
		{
			size_t cp = 0;
			while (cp <= cols[11].size())
			{
				const size_t comma = cols[11].find(',', cp);
				const std::string tok = (comma == std::string::npos) ? cols[11].substr(cp) : cols[11].substr(cp, comma - cp);
				if (!tok.empty())
					c.rootConsts.push_back(static_cast<uint32_t>(std::strtoul(tok.c_str(), nullptr, 10)));
				if (comma == std::string::npos)
					break;
				cp = comma + 1u;
			}
		}

		ParseTableBindings(cols[12], false, c.bindings);
		ParseTableBindings(cols[13], true, c.bindings);

		// Real SRV/UAV texture dimensions from param 0 descriptor table:
		// Flow: p0[0]=in, p0[1]=UAV, p0[2]=unused buffer.
		// U-Net (Pool/Conv/Decoder): p0[0]=in, p0[1]=in/skip, p0[2]=UAV.
		const bool isFlow = (layer->family == xefg_cuda::Family::Flow);
		const bool isDecoder = (layer->family == xefg_cuda::Family::Decoder);
		const uint32_t outSlot = isFlow ? 1u : 2u;
		ExtractTableSlotDims(cols[12], 0u, 0u, c.inW, c.inH);
		if (isDecoder)
			ExtractTableSlotDims(cols[12], 0u, 1u, c.skipW, c.skipH);
		ExtractTableSlotDims(cols[13], 0u, outSlot, c.outW, c.outH);

		if (c.outW == 0u || c.outH == 0u)
		{
			c.outW = c.gx * static_cast<uint32_t>(layer->intelW);
			c.outH = c.gy * static_cast<uint32_t>(layer->intelH);
		}
		if (c.inW == 0u || c.inH == 0u)
		{
			const bool isPool = (layer->family == xefg_cuda::Family::Pool &&
				(c.program == "aa016078" || c.program == "198d6bf8" || c.program == "dcd8becf" || c.program == "efbe3788"));
			c.inW = isPool ? (c.outW * 2u) : (isDecoder ? ((c.outW + 1u) / 2u) : c.outW);
			c.inH = isPool ? (c.outH * 2u) : (isDecoder ? ((c.outH + 1u) / 2u) : c.outH);
		}
		if (isDecoder && (c.skipW == 0u || c.skipH == 0u))
		{
			c.skipW = c.outW;
			c.skipH = c.outH;
		}

		bool dup = false;
		for (const auto& ex : cases)
		{
			if (ex.program == c.program && ex.gx == c.gx && ex.gy == c.gy && ex.gz == c.gz &&
			    ex.inW == c.inW && ex.inH == c.inH && ex.outW == c.outW && ex.outH == c.outH &&
			    ex.rootConsts == c.rootConsts && ex.bindings == c.bindings)
			{
				dup = true;
				break;
			}
		}
		if (!dup)
			cases.push_back(std::move(c));
	}
	return cases;
}

struct VerifyDiffStats
{
	bool match{ true };
	uint64_t diffTexels{ 0 };
	uint64_t totalTexels{ 0 };
	uint32_t maxAbs{ 0 };
	uint32_t firstX{ 0 };
	uint32_t firstY{ 0 };
	uint32_t firstZ{ 0 };
	bool edgeOnly{ false };
};

// Compares stock vs candidate readback buffers texel-by-texel, tracking diff_texels, max_abs (per byte/int8 lane),
// first mismatch coordinates, and whether all mismatches lie inside the final edge tile along X or Y.
inline VerifyDiffStats EvaluateVerifyTexelDiff(
	const uint8_t* refPtr, const uint64_t* refOffsets, const uint32_t* refPitches,
	const uint8_t* candPtr, const uint64_t* candOffsets, const uint32_t* candPitches,
	uint32_t width, uint32_t height, uint32_t slices, uint32_t bytesPerTexel,
	uint32_t tileW, uint32_t tileH) noexcept
{
	VerifyDiffStats st{};
	st.totalTexels = uint64_t(width) * uint64_t(height) * uint64_t(slices);
	const uint32_t edgeStartX = (width > tileW) ? (width - tileW) : 0u;
	const uint32_t edgeStartY = (height > tileH) ? (height - tileH) : 0u;
	bool anyDiff = false;
	bool allInEdgeTile = true;

	for (uint32_t z = 0; z < slices; ++z)
	{
		for (uint32_t y = 0; y < height; ++y)
		{
			const uint8_t* rr = refPtr + refOffsets[z] + size_t(y) * refPitches[z];
			const uint8_t* cr = candPtr + candOffsets[z] + size_t(y) * candPitches[z];
			for (uint32_t x = 0; x < width; ++x)
			{
				const size_t off = size_t(x) * bytesPerTexel;
				bool texDiff = false;
				for (uint32_t b = 0; b < bytesPerTexel; ++b)
				{
					if (rr[off + b] != cr[off + b])
					{
						texDiff = true;
						const int d = static_cast<int>(static_cast<int8_t>(rr[off + b])) -
						              static_cast<int>(static_cast<int8_t>(cr[off + b]));
						const uint32_t ad = static_cast<uint32_t>(d < 0 ? -d : d);
						if (ad > st.maxAbs)
							st.maxAbs = ad;
					}
				}
				if (texDiff)
				{
					if (!anyDiff)
					{
						anyDiff = true;
						st.firstX = x;
						st.firstY = y;
						st.firstZ = z;
					}
					++st.diffTexels;
					if (x < edgeStartX && y < edgeStartY)
						allInEdgeTile = false;
				}
			}
		}
	}
	st.match = !anyDiff;
	st.edgeOnly = anyDiff && allInEdgeTile;
	return st;
}

struct LayerVerifyRow
{
	std::string layer;
	std::string shape;
	uint32_t gx{ 0 };
	uint32_t gy{ 0 };
	uint32_t gz{ 0 };
	std::string variant;
	std::string dataMode;
	std::string status; // "ok", "skipped_reject", "compile_failed", "exec_failed"
	bool match{ false };
	uint64_t diffTexels{ 0 };
	uint64_t totalTexels{ 0 };
	uint32_t maxAbs{ 0 };
	std::string firstXyz{ "-" };
	bool edgeOnly{ false };
};

inline std::string FormatLayerVerifyTsv(const std::vector<LayerVerifyRow>& rows, const std::string& headerComment = {})
{
	std::string out;
	out.reserve(rows.size() * 128u + 256u);
	if (!headerComment.empty())
	{
		out += "# ";
		out += headerComment;
		out += "\n";
	}
	out += "layer\tshape\tgx\tgy\tgz\tvariant\tdata\tstatus\tmatch\tdiff_texels\ttotal_texels\tmax_abs\tfirst_xyz\tedge_only\n";
	for (const auto& r : rows)
	{
		char buf[320]{};
		const char* matchStr = (r.status == "ok") ? (r.match ? "1" : "0") : "-";
		const char* edgeStr = (r.status == "ok" && !r.match) ? (r.edgeOnly ? "1" : "0") : "-";
		std::snprintf(buf, sizeof(buf), "%s\t%s\t%u\t%u\t%u\t%s\t%s\t%s\t%s\t%llu\t%llu\t%u\t%s\t%s\n",
			r.layer.c_str(), r.shape.c_str(), r.gx, r.gy, r.gz,
			r.variant.c_str(), r.dataMode.c_str(), r.status.c_str(), matchStr,
			static_cast<unsigned long long>(r.diffTexels),
			static_cast<unsigned long long>(r.totalTexels),
			r.maxAbs, r.firstXyz.c_str(), edgeStr);
		out += buf;
	}
	return out;
}

// Extracts the RTS0 serialized root signature payload from a DXBC container (skipping the 8-byte chunk header).
// If the blob does not start with "DXBC", returns it unchanged (already serialized).
// Returns an empty span if a DXBC container is truncated or lacks an RTS0 chunk.
inline std::span<const uint8_t> ExtractRts0(std::span<const uint8_t> blob) noexcept
{
	if (blob.size() < 4u || blob[0] != 'D' || blob[1] != 'X' || blob[2] != 'B' || blob[3] != 'C')
		return blob;
	if (blob.size() < 32u)
		return {};
	auto readU32 = [&](size_t off) noexcept -> uint32_t {
		return uint32_t(blob[off]) |
		       (uint32_t(blob[off + 1u]) << 8u) |
		       (uint32_t(blob[off + 2u]) << 16u) |
		       (uint32_t(blob[off + 3u]) << 24u);
	};
	const uint32_t numChunks = readU32(28u);
	const uint64_t tableBytes = uint64_t(numChunks) * 4ull;
	if (32ull + tableBytes > blob.size())
		return {};
	for (uint32_t i = 0; i < numChunks; ++i)
	{
		const uint32_t off = readU32(32u + size_t(i) * 4u);
		if (uint64_t(off) + 8ull > blob.size())
			return {};
		if (blob[off] == 'R' && blob[off + 1u] == 'T' && blob[off + 2u] == 'S' && blob[off + 3u] == '0')
		{
			const uint32_t sz = readU32(size_t(off) + 4u);
			if (uint64_t(off) + 8ull + uint64_t(sz) > blob.size())
				return {};
			return blob.subspan(size_t(off) + 8u, sz);
		}
	}
	return {};
}

} // namespace xefg_layer_bench
