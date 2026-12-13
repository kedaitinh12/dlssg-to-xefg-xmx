#include "vulkan/SpirvDotFuse.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int gChecks = 0;
int gFailures = 0;

void Check(bool cond, const char* expr, int line)
{
    ++gChecks;
    if (!cond) {
        ++gFailures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kOpTypeInt = 21u;
constexpr uint32_t kOpConstant = 43u;
constexpr uint32_t kOpIAdd = 128u;
constexpr uint32_t kOpSDot = 4450u;
constexpr uint32_t kOpUDot = 4451u;
constexpr uint32_t kOpSDotAccSat = 4453u;
constexpr uint32_t kOpUDotAccSat = 4454u;

uint32_t Word0(uint32_t wc, uint32_t op) { return (wc << 16) | op; }

std::vector<uint32_t> MakeHeader(uint32_t bound)
{
    return { kSpirvMagic, 0x00010600u, 0u, bound, 0u };
}

void AppendInst(std::vector<uint32_t>& m, uint32_t op, std::initializer_list<uint32_t> ops)
{
    m.push_back(Word0(static_cast<uint32_t>(1 + ops.size()), op));
    m.insert(m.end(), ops.begin(), ops.end());
}

struct ModuleStats
{
    size_t sdot = 0;
    size_t udot = 0;
    size_t sdotAccSat = 0;
    size_t udotAccSat = 0;
    size_t remainingFusable = 0;
    bool validStream = false;
};

ModuleStats InspectModule(const std::vector<uint32_t>& spirv)
{
    ModuleStats s{};
    constexpr size_t Header = 5;
    if (spirv.size() <= Header) return s;
    const uint32_t bound = spirv[3];
    std::vector<uint32_t> uses(bound), types(bound);
    std::vector<bool> intTypes(bound);
    std::vector<size_t> dots(bound, 0);

    size_t i = Header;
    while (i < spirv.size()) {
        const uint32_t op = spirv[i] & 0xFFFFu;
        const uint32_t wc = spirv[i] >> 16;
        if (wc == 0 || i + wc > spirv.size()) return s;
        for (uint32_t w = 1; w < wc; ++w)
            if (spirv[i + w] < bound) uses[spirv[i + w]]++;
        if (op == kOpTypeInt && wc >= 2 && spirv[i + 1] < bound)
            intTypes[spirv[i + 1]] = true;
        else if (wc >= 3 && spirv[i + 1] < bound && intTypes[spirv[i + 1]] && spirv[i + 2] < bound &&
                 op != 5u && op != 6u && op != 71u && op != 72u)
            types[spirv[i + 2]] = spirv[i + 1];
        if (op == kOpSDot && wc == 6 && spirv[i + 2] < bound) {
            ++s.sdot;
            dots[spirv[i + 2]] = i;
            uses[spirv[i + 2]]--;
        } else if (op == kOpUDot && wc == 6 && spirv[i + 2] < bound) {
            ++s.udot;
            dots[spirv[i + 2]] = i;
            uses[spirv[i + 2]]--;
        } else if (op == kOpSDotAccSat) {
            ++s.sdotAccSat;
        } else if (op == kOpUDotAccSat) {
            ++s.udotAccSat;
        }
        i += wc;
    }
    s.validStream = (i == spirv.size());

    i = Header;
    while (i < spirv.size()) {
        const uint32_t wc = spirv[i] >> 16;
        if (spirv[i] == Word0(5u, kOpIAdd)) {
            for (int k = 0; k < 2; ++k) {
                const uint32_t dot = spirv[i + 3 + k];
                const uint32_t acc = spirv[i + 4 - k];
                const size_t d = dot < bound ? dots[dot] : 0;
                if (d && uses[dot] == 1 && spirv[d + 1] == spirv[i + 1] && acc < bound && types[acc] == spirv[i + 1]) {
                    ++s.remainingFusable;
                    break;
                }
            }
        }
        i += wc;
    }
    return s;
}

void TestSyntheticModules()
{
    // 1. OpSDot as operand 1 of OpIAdd
    {
        auto m = MakeHeader(16);
        AppendInst(m, kOpTypeInt, { 1, 32, 1 });       // %1 = int32
        AppendInst(m, kOpConstant, { 1, 2, 10 });      // %2 = v1
        AppendInst(m, kOpConstant, { 1, 3, 20 });      // %3 = v2
        AppendInst(m, kOpConstant, { 1, 4, 30 });      // %4 = acc
        AppendInst(m, kOpSDot, { 1, 5, 2, 3, 0 });     // %5 = OpSDot %1 %2 %3 0
        AppendInst(m, kOpIAdd, { 1, 6, 5, 4 });        // %6 = OpIAdd %1 %5 %4 (dot is op1)
        const size_t origSize = m.size();
        const size_t fused = xvk::FuseDotAccumulate(m);
        CHECK(fused == 1);
        CHECK(m.size() == origSize - 4);
        CHECK(m[3] == 16);
        const auto st = InspectModule(m);
        CHECK(st.validStream);
        CHECK(st.sdot == 0);
        CHECK(st.sdotAccSat == 1);
        CHECK(st.remainingFusable == 0);
    }

    // 2. OpSDot as operand 2 of OpIAdd
    {
        auto m = MakeHeader(16);
        AppendInst(m, kOpTypeInt, { 1, 32, 1 });
        AppendInst(m, kOpConstant, { 1, 2, 10 });
        AppendInst(m, kOpConstant, { 1, 3, 20 });
        AppendInst(m, kOpConstant, { 1, 4, 30 });
        AppendInst(m, kOpSDot, { 1, 5, 2, 3, 0 });
        AppendInst(m, kOpIAdd, { 1, 6, 4, 5 });        // dot is op2
        const size_t origSize = m.size();
        const size_t fused = xvk::FuseDotAccumulate(m);
        CHECK(fused == 1);
        CHECK(m.size() == origSize - 4);
        CHECK(m[3] == 16);
        const auto st = InspectModule(m);
        CHECK(st.validStream);
        CHECK(st.sdot == 0);
        CHECK(st.sdotAccSat == 1);
    }

    // 3. uses == 2 -> must NOT fuse
    {
        auto m = MakeHeader(16);
        AppendInst(m, kOpTypeInt, { 1, 32, 1 });
        AppendInst(m, kOpConstant, { 1, 2, 10 });
        AppendInst(m, kOpConstant, { 1, 3, 20 });
        AppendInst(m, kOpConstant, { 1, 4, 30 });
        AppendInst(m, kOpSDot, { 1, 5, 2, 3, 0 });
        AppendInst(m, kOpIAdd, { 1, 6, 5, 4 });
        AppendInst(m, kOpIAdd, { 1, 7, 5, 6 });        // second use of %5
        const auto orig = m;
        CHECK(xvk::FuseDotAccumulate(m) == 0);
        CHECK(m == orig);
    }

    // 4. Accumulator type mismatch -> must NOT fuse
    {
        auto m = MakeHeader(16);
        AppendInst(m, kOpTypeInt, { 1, 32, 1 });       // %1 = sint32
        AppendInst(m, kOpTypeInt, { 2, 32, 0 });       // %2 = uint32
        AppendInst(m, kOpConstant, { 1, 3, 10 });
        AppendInst(m, kOpConstant, { 1, 4, 20 });
        AppendInst(m, kOpConstant, { 2, 5, 30 });      // %5 has type %2 (uint32)
        AppendInst(m, kOpSDot, { 1, 6, 3, 4, 0 });     // %6 has type %1 (sint32)
        AppendInst(m, kOpIAdd, { 1, 7, 6, 5 });        // acc %5 has type %2 != %1
        const auto orig = m;
        CHECK(xvk::FuseDotAccumulate(m) == 0);
        CHECK(m == orig);
    }

    // 5. OpUDot -> OpUDotAccSat
    {
        auto m = MakeHeader(16);
        AppendInst(m, kOpTypeInt, { 1, 32, 0 });       // uint32
        AppendInst(m, kOpConstant, { 1, 2, 10 });
        AppendInst(m, kOpConstant, { 1, 3, 20 });
        AppendInst(m, kOpConstant, { 1, 4, 30 });
        AppendInst(m, kOpUDot, { 1, 5, 2, 3, 0 });
        AppendInst(m, kOpIAdd, { 1, 6, 4, 5 });
        const size_t origSize = m.size();
        const size_t fused = xvk::FuseDotAccumulate(m);
        CHECK(fused == 1);
        CHECK(m.size() == origSize - 4);
        CHECK(m[3] == 16);
        const auto st = InspectModule(m);
        CHECK(st.validStream);
        CHECK(st.udot == 0);
        CHECK(st.udotAccSat == 1);
        CHECK(st.sdotAccSat == 0);
    }

    // 6. Truncated module -> preserved unchanged
    {
        auto m = MakeHeader(16);
        AppendInst(m, kOpTypeInt, { 1, 32, 1 });
        AppendInst(m, kOpConstant, { 1, 2, 10 });
        AppendInst(m, kOpConstant, { 1, 3, 20 });
        AppendInst(m, kOpConstant, { 1, 4, 30 });
        AppendInst(m, kOpSDot, { 1, 5, 2, 3, 0 });
        AppendInst(m, kOpIAdd, { 1, 6, 5, 4 });
        m.pop_back(); // truncate last instruction
        const auto orig = m;
        CHECK(xvk::FuseDotAccumulate(m) == 0);
        CHECK(m == orig);
    }

    // 7. Empty / too-short module -> preserved unchanged
    {
        std::vector<uint32_t> tiny = { kSpirvMagic, 0x00010600u };
        const auto orig = tiny;
        CHECK(xvk::FuseDotAccumulate(tiny) == 0);
        CHECK(tiny == orig);
    }
}

void TestPolicy()
{
    {
        const auto d = xvk::ResolveDotFuse(0x1002u, true, nullptr);
        CHECK(d.on == true);
        CHECK(std::strcmp(d.reason, "amd_accelerated") == 0);
    }
    {
        const auto d = xvk::ResolveDotFuse(0x1002u, true, L"");
        CHECK(d.on == true);
        CHECK(std::strcmp(d.reason, "amd_accelerated") == 0);
    }
    {
        const auto d = xvk::ResolveDotFuse(0x1002u, true, L"1");
        CHECK(d.on == true);
        CHECK(std::strcmp(d.reason, "amd_accelerated") == 0);
    }
    {
        const auto d = xvk::ResolveDotFuse(0x1002u, true, L"0");
        CHECK(d.on == false);
        CHECK(std::strcmp(d.reason, "env_off") == 0);
    }
    {
        const auto d = xvk::ResolveDotFuse(0x10DEu, true, nullptr);
        CHECK(d.on == false);
        CHECK(std::strcmp(d.reason, "not_amd") == 0);
    }
    {
        // No force-enable on non-AMD even if env=1
        const auto d = xvk::ResolveDotFuse(0x10DEu, true, L"1");
        CHECK(d.on == false);
        CHECK(std::strcmp(d.reason, "not_amd") == 0);
    }
    {
        const auto d = xvk::ResolveDotFuse(0x8086u, true, nullptr);
        CHECK(d.on == false);
        CHECK(std::strcmp(d.reason, "not_amd") == 0);
    }
    {
        const auto d = xvk::ResolveDotFuse(0x1002u, false, nullptr);
        CHECK(d.on == false);
        CHECK(std::strcmp(d.reason, "not_accelerated") == 0);
    }
}

void TestRealVulkanPrograms(const std::filesystem::path& dir, const std::filesystem::path& dumpDir)
{
    std::error_code ec;
    CHECK(std::filesystem::is_directory(dir, ec));
    if (!std::filesystem::is_directory(dir, ec)) return;

    if (!dumpDir.empty())
        std::filesystem::create_directories(dumpDir, ec);

    size_t spvFiles = 0;
    size_t programsWithDot = 0;
    size_t totalSDot = 0;
    size_t totalUDot = 0;
    size_t totalFused = 0;

    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() != ".spv") continue;
        ++spvFiles;

        std::ifstream in(entry.path(), std::ios::binary | std::ios::ate);
        CHECK(static_cast<bool>(in));
        const auto sz = static_cast<size_t>(in.tellg());
        CHECK(sz >= 20 && (sz % 4u) == 0u);
        std::vector<uint32_t> words(sz / 4u);
        in.seekg(0, std::ios::beg);
        CHECK(static_cast<bool>(in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(sz))));

        const uint32_t origBound = words[3];
        const size_t origWords = words.size();
        const auto before = InspectModule(words);
        CHECK(before.validStream);

        if (before.sdot > 0 || before.udot > 0)
            ++programsWithDot;
        totalSDot += before.sdot;
        totalUDot += before.udot;

        const size_t fused = xvk::FuseDotAccumulate(words);
        totalFused += fused;

        CHECK(words[3] == origBound);
        CHECK(words.size() == origWords - 4u * fused);

        const auto after = InspectModule(words);
        CHECK(after.validStream);
        CHECK(after.remainingFusable == 0);
        CHECK(after.sdotAccSat == before.sdotAccSat + fused);
        CHECK(after.sdot + fused == before.sdot);

        // Idempotent second pass
        const auto afterFirst = words;
        CHECK(xvk::FuseDotAccumulate(words) == 0);
        CHECK(words == afterFirst);

        if (!dumpDir.empty() && fused > 0) {
            const auto outPath = dumpDir / entry.path().filename();
            std::ofstream out(outPath, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4u));
        }
    }

    std::printf("real vulkan programs: %zu .spv files, %zu with dot, %zu OpSDot, %zu OpUDot, %zu fused\n",
                spvFiles, programsWithDot, totalSDot, totalUDot, totalFused);
    CHECK(programsWithDot == 57);
    CHECK(totalSDot == 35876);
    CHECK(totalUDot == 0);
    CHECK(totalFused == 35506);
}

} // namespace

int main(int argc, char** argv)
{
    TestSyntheticModules();
    TestPolicy();

    std::filesystem::path realDir;
    std::filesystem::path dumpDir;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--real") == 0 && i + 1 < argc) {
            realDir = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-fused") == 0 && i + 1 < argc) {
            dumpDir = argv[++i];
        }
    }

    if (realDir.empty()) {
        // Default lookup relative to tests/vulkan_runtime or repo root
        const std::filesystem::path candidates[] = {
            "third_party/xefg_mfg_programs/vulkan",
            "../../third_party/xefg_mfg_programs/vulkan",
        };
        for (const auto& c : candidates) {
            std::error_code ec;
            if (std::filesystem::is_directory(c, ec)) {
                realDir = c;
                break;
            }
        }
    }

    if (!realDir.empty())
        TestRealVulkanPrograms(realDir, dumpDir);

    std::printf("spirv_dot_fuse_test: %d checks, %d failed\n", gChecks, gFailures);
    return gFailures ? 1 : 0;
}
