#include "NGX.h"
#include <cstdio>
#include <chrono>
#include <string_view>
#ifdef _WIN32
#include <Windows.h>
#endif
struct Params final : NGXParameter {
    int current = -1, legacy = -1;
    void Set(const char* name, int v) override {
        if (std::string_view(name) == "FrameInterpolation.SupportsInterpolationTime") current = v;
        if (std::string_view(name) == "DLSSG.SupportsInterpolationTime") legacy = v;
    }
    NGXResult Get(const char*, int*) const override { return NGX_FAIL; }
#define UNUSED_TYPE(T) void Set(const char*, T) override {} NGXResult Get(const char*, T*) const override { return NGX_FAIL; }
    UNUSED_TYPE(unsigned long long)
    UNUSED_TYPE(float)
    UNUSED_TYPE(double)
    UNUSED_TYPE(unsigned int)
    UNUSED_TYPE(ID3D11Resource*)
    UNUSED_TYPE(ID3D12Resource*)
    UNUSED_TYPE(void*)
#undef UNUSED_TYPE
    void Reset() override { current = legacy = -1; }
};
using Populate = NGXResult (*)(NGXParameter*);
static bool check(Populate fn, int expected) {
    for (int i = 1; i <= 3; ++i) {
        Params p;
        auto start = std::chrono::steady_clock::now();
        auto result = fn(&p);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        std::printf("call=%d NGX=0x%08x current=%d legacy=%d ms=%.3f\n", i, unsigned(result), p.current, p.legacy, ms);
        if (result != NGX_SUCCESS || p.current != expected || p.legacy != expected) return false;
#ifdef _WIN32
        if (GetModuleHandleW(L"libxess_fg.dll")) {
            std::puts("Unexpected live XeFG module after query"); return false;
        }
#endif
    }
    return true;
}
#ifdef _WIN32
int main() {
    if (GetFileAttributesW(L"libxess_fg.dll") == INVALID_FILE_ATTRIBUTES) {
        std::puts("Missing libxess_fg.dll in working directory"); return 2;
    }
    auto mod = LoadLibraryW(L".\\dlssg_to_xefg_intel_is_better.dll");
    if (!mod) { std::printf("LoadLibraryW failed: %lu\n", GetLastError()); return 3; }
    if (GetModuleHandleW(L"libxess_fg.dll")) {
        std::puts("Inconclusive: XeFG already loaded before Populate"); return 4;
    }
    auto fn = reinterpret_cast<Populate>(GetProcAddress(mod, "NVSDK_NGX_D3D12_PopulateParameters_Impl"));
    if (!fn) { std::puts("Populate export missing"); return 5; }
    if (!check(fn, 1)) return 6;
    std::puts("Standalone pre-Init capability PASS");
    return 0;
}
#endif
