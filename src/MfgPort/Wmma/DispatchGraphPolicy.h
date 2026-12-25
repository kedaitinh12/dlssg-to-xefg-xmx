#pragma once
// Pure cross-platform policy, aggregation, edge-graph, and TSV formatting helpers for
// XEFG_DISPATCH_DUMP=1 (v17r51 Phase 0: per-dispatch GPU timing & producer->consumer graph).
// Zero Win32/D3D12 dependencies so Linux CI unit tests exercise the exact production logic.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace xefg_dispatch_dump
{

enum class DispatchGroup : uint8_t
{
    Unet = 0,
    Flow = 1,
    Stock = 2,
};

enum class DispatchMode : uint8_t
{
    Stock = 0,
    Dot4 = 1,
    Native = 2,
    Chain = 3,
};

enum class ResourceAccess : uint8_t
{
    Srv = 0,
    Uav = 1,
};

inline constexpr uint64_t kTimestampSentinel = 0xDEADBEEFDEADBEEFull;
inline constexpr uint32_t kMaxDumpDispatches = 512u;
inline constexpr uint32_t kDefaultDumpAt = 120u;
inline constexpr uint32_t kMaxDumpCount = 8u;
inline constexpr uint32_t kReadbackTimeoutFrames = 120u;

// v17r58b: multi-frame consecutive dump trigger.
// First capture starts strictly on frameIndex == 1 (pair start) once execCount >= dumpAt
// (or immediately if frameIndex == 0 when caller doesn't supply a frame index).
// Subsequent captures in the burst run on the next consecutive ExecuteDot4 calls.
inline constexpr bool ShouldStartMultiDump(uint32_t execCount, uint32_t dumpAt,
                                           uint32_t frameIndex, uint32_t capturedSoFar,
                                           uint32_t dumpCount) noexcept
{
    if (dumpCount == 0u || capturedSoFar >= dumpCount)
        return false;
    if (capturedSoFar > 0u)
        return true;
    if (execCount < dumpAt)
        return false;
    return (frameIndex == 0u || frameIndex == 1u);
}

inline std::string FormatDumpFilename(uint32_t w, uint32_t h, int32_t model, const std::string& arch,
                                      uint32_t frameIndex, uint32_t frameCount,
                                      uint32_t captureSeq, uint32_t dumpCount)
{
    char fname[160]{};
    if (dumpCount <= 1u && frameCount == 0u)
    {
        std::snprintf(fname, sizeof(fname), "dispatch_graph_%ux%u_m%d_%s.tsv",
            w, h, model, arch.c_str());
    }
    else
    {
        std::snprintf(fname, sizeof(fname), "dispatch_graph_%ux%u_m%d_%s_f%u_i%u_s%u.tsv",
            w, h, model, arch.c_str(), frameCount, frameIndex, captureSeq);
    }
    return fname;
}

inline constexpr const char* DispatchGroupName(DispatchGroup g) noexcept
{
    switch (g)
    {
    case DispatchGroup::Unet: return "unet";
    case DispatchGroup::Flow: return "flow";
    case DispatchGroup::Stock: return "stock";
    default: return "unknown";
    }
}

inline constexpr const char* DispatchModeName(DispatchMode m) noexcept
{
    switch (m)
    {
    case DispatchMode::Stock: return "stock";
    case DispatchMode::Dot4: return "dot4";
    case DispatchMode::Native: return "native";
    case DispatchMode::Chain: return "chain";
    default: return "unknown";
    }
}

inline constexpr DispatchGroup ClassifyLayerGroup(uint8_t layer1Based) noexcept
{
    if (layer1Based >= 1u && layer1Based <= 11u)
        return DispatchGroup::Unet;
    if (layer1Based >= 12u && layer1Based <= 17u)
        return DispatchGroup::Flow;
    return DispatchGroup::Stock;
}

inline uint64_t Fnv1a64(const void* data, size_t len) noexcept
{
    uint64_t h = 14695981039346656037ull;
    if (!data || len == 0)
        return h;
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i)
    {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline std::string FormatStockPsoTag(size_t blobBytes, uint64_t fnv64)
{
    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "stock:%zu:%016llx",
        blobBytes, static_cast<unsigned long long>(fnv64));
    return buf;
}

inline double TicksToMicros(uint64_t startTick, uint64_t endTick, uint64_t freqHz) noexcept
{
    if (freqHz == 0u || endTick < startTick)
        return 0.0;
    return static_cast<double>(endTick - startTick) * 1.0e6 / static_cast<double>(freqHz);
}

inline bool AreTimestampsReady(const uint64_t* ticks, size_t count) noexcept
{
    if (!ticks || count == 0u)
        return false;
    for (size_t i = 0; i < count; ++i)
    {
        if (ticks[i] == kTimestampSentinel)
            return false;
    }
    return true;
}

inline double ComputePercentileUs(std::vector<double> samples, double q) noexcept
{
    if (samples.empty())
        return 0.0;
    std::sort(samples.begin(), samples.end());
    if (q <= 0.0)
        return samples.front();
    if (q >= 1.0)
        return samples.back();
    const double pos = q * static_cast<double>(samples.size() - 1u);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1u, samples.size() - 1u);
    const double frac = pos - static_cast<double>(lo);
    return samples[lo] + (samples[hi] - samples[lo]) * frac;
}

struct ResourceSlotRecord
{
    uint8_t tableParam{0};
    uint8_t slotIndex{0};
    ResourceAccess access{ResourceAccess::Srv};
    uint64_t resourcePtr{0};
    std::string debugName;
    uint32_t width{0};
    uint32_t height{0};
    uint32_t format{0};
};

struct DispatchRecord
{
    uint32_t index{0};
    uint8_t layer1Based{0};
    DispatchGroup group{DispatchGroup::Stock};
    DispatchMode mode{DispatchMode::Stock};
    std::string name;
    uint32_t gx{0};
    uint32_t gy{0};
    uint32_t gz{0};
    uint32_t barriersBefore{0};
    std::vector<uint32_t> rootConsts;
    std::vector<ResourceSlotRecord> resources;
    uint64_t startTick{0};
    uint64_t endTick{0};
    double p90Us{-1.0}; // >= 0 when aggregated across multiple measured executes (e.g. XeFgGraphProbe)
    uint32_t frameIndex{0};
    uint32_t frameCount{0};
};

struct GroupTotals
{
    double totalUs{0.0};
    double unetUs{0.0};
    double flowUs{0.0};
    double stockUs{0.0};
    uint32_t totalCount{0};
    uint32_t unetCount{0};
    uint32_t flowCount{0};
    uint32_t stockCount{0};
};

inline GroupTotals ComputeGroupTotals(const std::vector<DispatchRecord>& records, uint64_t freqHz) noexcept
{
    GroupTotals t{};
    for (const auto& r : records)
    {
        const double us = TicksToMicros(r.startTick, r.endTick, freqHz);
        t.totalUs += us;
        ++t.totalCount;
        switch (r.group)
        {
        case DispatchGroup::Unet:
            t.unetUs += us;
            ++t.unetCount;
            break;
        case DispatchGroup::Flow:
            t.flowUs += us;
            ++t.flowCount;
            break;
        case DispatchGroup::Stock:
        default:
            t.stockUs += us;
            ++t.stockCount;
            break;
        }
    }
    return t;
}

struct ResourceEdge
{
    uint64_t resourcePtr{0};
    std::string debugName;
    uint32_t width{0};
    uint32_t height{0};
    uint32_t format{0};
    std::vector<uint32_t> writers;
    std::vector<uint32_t> readers;

    bool IsIntermediate() const noexcept
    {
        return !writers.empty() && !readers.empty();
    }
};

inline std::vector<ResourceEdge> BuildProducerConsumerEdges(const std::vector<DispatchRecord>& records)
{
    std::vector<ResourceEdge> edges;
    std::map<uint64_t, size_t> ptrToIdx;

    auto appendUnique = [](std::vector<uint32_t>& vec, uint32_t val) {
        if (std::find(vec.begin(), vec.end(), val) == vec.end())
            vec.push_back(val);
    };

    for (const auto& rec : records)
    {
        for (const auto& slot : rec.resources)
        {
            if (slot.resourcePtr == 0u)
                continue;
            auto it = ptrToIdx.find(slot.resourcePtr);
            size_t idx = 0;
            if (it == ptrToIdx.end())
            {
                idx = edges.size();
                ptrToIdx.emplace(slot.resourcePtr, idx);
                ResourceEdge e{};
                e.resourcePtr = slot.resourcePtr;
                e.debugName = slot.debugName;
                e.width = slot.width;
                e.height = slot.height;
                e.format = slot.format;
                edges.push_back(std::move(e));
            }
            else
            {
                idx = it->second;
                if (edges[idx].debugName.empty() && !slot.debugName.empty())
                    edges[idx].debugName = slot.debugName;
                if (edges[idx].width == 0 && slot.width != 0)
                {
                    edges[idx].width = slot.width;
                    edges[idx].height = slot.height;
                    edges[idx].format = slot.format;
                }
            }

            if (slot.access == ResourceAccess::Uav)
                appendUnique(edges[idx].writers, rec.index);
            else
                appendUnique(edges[idx].readers, rec.index);
        }
    }
    return edges;
}

inline std::string FormatResourceSlot(const ResourceSlotRecord& s)
{
    char buf[160]{};
    std::snprintf(buf, sizeof(buf), "p%u[%u]=0x%llx(%s,%ux%u,fmt=%u)",
        static_cast<unsigned>(s.tableParam),
        static_cast<unsigned>(s.slotIndex),
        static_cast<unsigned long long>(s.resourcePtr),
        s.debugName.empty() ? "-" : s.debugName.c_str(),
        s.width, s.height, s.format);
    return buf;
}

inline std::string JoinU32(const std::vector<uint32_t>& vals, const char* sep)
{
    std::string out;
    for (size_t i = 0; i < vals.size(); ++i)
    {
        if (i > 0)
            out += sep;
        out += std::to_string(vals[i]);
    }
    return out;
}

inline std::string FormatDispatchGraphTsv(const std::vector<DispatchRecord>& records,
                                          uint64_t freqHz,
                                          const std::string& headerComment)
{
    std::string out;
    out.reserve(records.size() * 256u + 4096u);
    if (!headerComment.empty())
    {
        out += "# ";
        out += headerComment;
        out += "\n";
    }
    {
        char fbuf[96]{};
        std::snprintf(fbuf, sizeof(fbuf), "# timestamp_freq_hz=%llu\tdispatches=%zu\n",
            static_cast<unsigned long long>(freqHz), records.size());
        out += fbuf;
    }
    out += "idx\tname\tgroup\tmode\tgx\tgy\tgz\tbarriers_before\tticks\tus\tp90_us\troot_consts\tsrv\tuav\tframe_index\tframe_count\n";

    for (const auto& r : records)
    {
        const uint64_t ticks = (r.endTick >= r.startTick) ? (r.endTick - r.startTick) : 0ull;
        const double us = TicksToMicros(r.startTick, r.endTick, freqHz);
        const double p90 = (r.p90Us >= 0.0) ? r.p90Us : us;
        std::string srvStr, uavStr;
        for (const auto& s : r.resources)
        {
            std::string& dst = (s.access == ResourceAccess::Uav) ? uavStr : srvStr;
            if (!dst.empty())
                dst += ';';
            dst += FormatResourceSlot(s);
        }
        char row[256]{};
        std::snprintf(row, sizeof(row), "%u\t%s\t%s\t%s\t%u\t%u\t%u\t%u\t%llu\t%.3f\t%.3f\t",
            r.index, r.name.c_str(), DispatchGroupName(r.group), DispatchModeName(r.mode),
            r.gx, r.gy, r.gz, r.barriersBefore,
            static_cast<unsigned long long>(ticks), us, p90);
        out += row;
        out += r.rootConsts.empty() ? "-" : JoinU32(r.rootConsts, ",");
        out += '\t';
        out += srvStr.empty() ? "-" : srvStr;
        out += '\t';
        out += uavStr.empty() ? "-" : uavStr;
        out += '\t';
        out += std::to_string(r.frameIndex);
        out += '\t';
        out += std::to_string(r.frameCount);
        out += '\n';
    }

    const GroupTotals totals = ComputeGroupTotals(records, freqHz);
    auto pct = [&](double part) -> double {
        return totals.totalUs > 0.0 ? (part * 100.0 / totals.totalUs) : 0.0;
    };
    out += "\n# SUMMARY\n";
    out += "group\tcount\ttotal_us\tpct\n";
    char sbuf[160]{};
    std::snprintf(sbuf, sizeof(sbuf), "total\t%u\t%.3f\t100.00\n", totals.totalCount, totals.totalUs);
    out += sbuf;
    std::snprintf(sbuf, sizeof(sbuf), "unet\t%u\t%.3f\t%.2f\n", totals.unetCount, totals.unetUs, pct(totals.unetUs));
    out += sbuf;
    std::snprintf(sbuf, sizeof(sbuf), "flow\t%u\t%.3f\t%.2f\n", totals.flowCount, totals.flowUs, pct(totals.flowUs));
    out += sbuf;
    std::snprintf(sbuf, sizeof(sbuf), "stock\t%u\t%.3f\t%.2f\n", totals.stockCount, totals.stockUs, pct(totals.stockUs));
    out += sbuf;

    const auto edges = BuildProducerConsumerEdges(records);
    out += "\n# PRODUCER_CONSUMER_EDGES\n";
    out += "resource\tdebug_name\twidth\theight\tformat\tintermediate\twriters\treaders\n";
    for (const auto& e : edges)
    {
        char ebuf[192]{};
        std::snprintf(ebuf, sizeof(ebuf), "0x%llx\t%s\t%u\t%u\t%u\t%s\t",
            static_cast<unsigned long long>(e.resourcePtr),
            e.debugName.empty() ? "-" : e.debugName.c_str(),
            e.width, e.height, e.format,
            e.IsIntermediate() ? "yes" : "no");
        out += ebuf;
        out += e.writers.empty() ? "-" : JoinU32(e.writers, ",");
        out += '\t';
        out += e.readers.empty() ? "-" : JoinU32(e.readers, ",");
        out += '\n';
    }
    return out;
}

} // namespace xefg_dispatch_dump
