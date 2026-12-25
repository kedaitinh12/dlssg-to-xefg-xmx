#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform per-layer WMMA disable mask policy for live in-game ghosting bisection (v17r58m).
// Zero Win32/D3D12 dependencies so Linux CI unit tests exercise the exact production parser and mask logic.

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace xefg_wmma_mask
{

inline constexpr uint32_t kLayerCount = 17u;
inline constexpr uint32_t kAllLayersMask = 0x1FFFFu;
inline constexpr uint32_t kUNetMask = 0x7FFu;       // bits 0..10
inline constexpr uint32_t kFlowMask = 0x1F800u;     // bits 11..16
inline constexpr uint32_t kSuspectMask = 0x1C000u;  // bits 14..16 (55e5d6b9, 34517926, 3453044)

// Exact 17 program names matching xefg_cuda::kLayers (1-based layer 1..17, bit = layer - 1).
inline constexpr std::array<std::string_view, kLayerCount> kLayerPrograms = {
    "aa016078", // bit 0
    "198d6bf8", // bit 1
    "dcd8becf", // bit 2
    "efbe3788", // bit 3
    "50f0c205", // bit 4
    "a3c3caa1", // bit 5
    "9481d452", // bit 6
    "06e97933", // bit 7
    "3ed03daf", // bit 8
    "748b0baf", // bit 9
    "cb391582", // bit 10
    "fc1b8a04", // bit 11
    "3459485",  // bit 12
    "3452733",  // bit 13
    "55e5d6b9", // bit 14
    "34517926", // bit 15
    "3453044",  // bit 16
};

struct ParseResult
{
    uint32_t offMask{0u};
    std::vector<std::string> unknown;
};

inline std::string TrimLowerAscii(std::string_view sv)
{
    size_t b = 0;
    while (b < sv.size() && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n'))
        ++b;
    size_t e = sv.size();
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n'))
        --e;
    std::string out;
    out.reserve(e - b);
    for (size_t i = b; i < e; ++i)
    {
        char c = sv[i];
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
        out.push_back(c);
    }
    return out;
}

inline ParseResult ParseWmmaLayerOffDetailed(std::string_view text)
{
    ParseResult res{};
    // Notepad "UTF-8 with BOM" prefix.
    if (text.size() >= 3 && text.substr(0, 3) == std::string_view("\xEF\xBB\xBF", 3))
        text.remove_prefix(3);
    // Take first non-empty, non-comment line; strip inline '#' comment.
    std::string_view line = text;
    size_t pos = 0;
    while (pos < text.size())
    {
        size_t nl = text.find('\n', pos);
        std::string_view cand = (nl == std::string_view::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        const size_t hash = cand.find('#');
        if (hash != std::string_view::npos)
            cand = cand.substr(0, hash);
        if (!TrimLowerAscii(cand).empty())
        {
            line = cand;
            break;
        }
        if (nl == std::string_view::npos)
            return res;
        pos = nl + 1;
    }

    const size_t hash = line.find('#');
    if (hash != std::string_view::npos)
        line = line.substr(0, hash);

    std::string cleaned = TrimLowerAscii(line);
    if (cleaned.empty())
        return res;

    // Strip optional "off=" prefix (used by dlssg_to_xefg_wmma_layers.txt).
    if (cleaned.rfind("off=", 0) == 0)
        cleaned = TrimLowerAscii(std::string_view(cleaned).substr(4));
    if (cleaned.empty())
        return res;

    size_t p = 0;
    while (p <= cleaned.size())
    {
        const size_t comma = cleaned.find(',', p);
        const std::string tok = TrimLowerAscii(comma == std::string_view::npos
            ? std::string_view(cleaned).substr(p)
            : std::string_view(cleaned).substr(p, comma - p));
        if (!tok.empty())
        {
            if (tok == "none")
            {
                // explicitly 0
            }
            else if (tok == "all")
            {
                res.offMask |= kAllLayersMask;
            }
            else if (tok == "unet")
            {
                res.offMask |= kUNetMask;
            }
            else if (tok == "flow")
            {
                res.offMask |= kFlowMask;
            }
            else if (tok == "suspect")
            {
                res.offMask |= kSuspectMask;
            }
            else
            {
                bool matched = false;
                for (uint32_t i = 0; i < kLayerCount; ++i)
                {
                    if (tok == kLayerPrograms[i])
                    {
                        res.offMask |= (1u << i);
                        matched = true;
                        break;
                    }
                }
                if (!matched)
                    res.unknown.push_back(tok);
            }
        }
        if (comma == std::string::npos)
            break;
        p = comma + 1;
    }
    res.offMask &= kAllLayersMask;
    return res;
}

inline uint32_t ParseWmmaLayerOff(std::string_view text, std::vector<std::string>* unknownOut = nullptr)
{
    auto res = ParseWmmaLayerOffDetailed(text);
    if (unknownOut)
        *unknownOut = std::move(res.unknown);
    return res.offMask;
}

// Returns true iff 1-based layer (1..17) is valid and NOT disabled in offMask.
inline constexpr bool WmmaLayerNativeEnabled(uint32_t offMask, uint8_t layer) noexcept
{
    if (layer < 1u || layer > kLayerCount)
        return false;
    return (offMask & (1u << (layer - 1u))) == 0u;
}

inline std::string FormatWmmaLayerOffJson(uint32_t offMask, std::string_view source,
                                          const std::vector<std::string>& unknown)
{
    char hexBuf[16]{};
    std::snprintf(hexBuf, sizeof(hexBuf), "0x%X", offMask & kAllLayersMask);
    std::string out = std::string("\"off\":\"") + hexBuf + "\",\"layers\":[";
    bool first = true;
    for (uint32_t i = 0; i < kLayerCount; ++i)
    {
        if ((offMask & (1u << i)) != 0u)
        {
            if (!first)
                out.push_back(',');
            first = false;
            out.push_back('"');
            out.append(kLayerPrograms[i]);
            out.push_back('"');
        }
    }
    out += "],\"source\":\"";
    out.append(source);
    out += "\",\"unknown\":[";
    for (size_t i = 0; i < unknown.size(); ++i)
    {
        if (i > 0)
            out.push_back(',');
        out.push_back('"');
        out += unknown[i];
        out.push_back('"');
    }
    out.push_back(']');
    return out;
}

} // namespace xefg_wmma_mask
