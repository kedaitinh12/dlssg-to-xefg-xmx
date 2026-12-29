// SPDX-License-Identifier: GPL-3.0-or-later
// The tensor-core kernels as the emulator's (cuda_emu.h), for the architecture __CUDA_ARCH__ names. Compiled once for
// each: chain_test.cpp finds them by their name in Kernels75, Kernels86 and Kernels120
#define XEFG_CUDA_EMU
#include "../../src/MfgPort/Cuda/xefg_cuda_layers.cu"
#include "../../src/MfgPort/Cuda/xefg_cuda_chain.cu"

#include "emu_kernels.h"

namespace
{
template <class T> T Argument(uint64_t v)
{
    if constexpr (std::is_pointer_v<T>) return reinterpret_cast<T>(v);
    else return v;
}
template <class... A, size_t... I> void CallWith(void (*kernel)(A...), const uint64_t* args, std::index_sequence<I...>)
{
    kernel(Argument<A>(args[I])...);
}
template <class... A> EmuKernel Of(void (*kernel)(A...))
{
    return {uint32_t(sizeof...(A)), [kernel](const uint64_t* args) { CallWith(kernel, args, std::index_sequence_for<A...>{}); }};
}
EmuKernel OfLayer(void (*kernel)(XefgCudaParams))
{
    return {uint32_t(sizeof(XefgCudaParams) / 8), [kernel](const uint64_t* args)
    {
        XefgCudaParams p;
        std::memcpy(&p, args, sizeof(p));
        kernel(p);
    }};
}
}

#define JOIN_(a, b) a##b
#define JOIN(a, b) JOIN_(a, b)
const EmuKernels& JOIN(Kernels, EMU_SM)()
{
    static const EmuKernels kernels = {
#define LAYER(name) {#name, OfLayer(&name)},
        LAYER(L_aa016078) LAYER(L_198d6bf8) LAYER(L_dcd8becf) LAYER(L_efbe3788) LAYER(L_50f0c205) LAYER(L_a3c3caa1)
        LAYER(L_9481d452) LAYER(L_06e97933) LAYER(L_3ed03daf) LAYER(L_748b0baf) LAYER(L_cb391582)
        LAYER(chain_down112) LAYER(chain_down32) LAYER(L_fc1b8a04) LAYER(L_3459485) LAYER(L_3452733) LAYER(L_flow16_acc17) LAYER(L_3453044)
#undef LAYER
#define HELPER(name) {#name, Of(&name)},
        HELPER(chain_up) HELPER(chain_up_texture) HELPER(chain_in) HELPER(chain_out) HELPER(chain_check)
        HELPER(chain_in_part) HELPER(chain_out_part)
        HELPER(chain_check_start) HELPER(chain_repack_w) HELPER(chain_repack_p) HELPER(chain_selftest_fill)
        HELPER(chain_selftest)
#undef HELPER
#define VARIANT(name, CIN, COUT, POOL, ND, XT) {#name, Of(&name)},
#include "../../src/MfgPort/Cuda/xefg_cuda_chain_variants.inc"
#undef VARIANT
    };
    return kernels;
}
