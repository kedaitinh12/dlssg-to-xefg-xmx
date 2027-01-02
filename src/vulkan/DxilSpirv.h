// XeFG's shaders for Vulkan, made on the user's computer: libxess_fg.dll hands its DXIL to CreateComputePipelineState (or the mod hands it the port's), and dxil-spirv
// (Hans-Kristian Arntzen for Valve, MIT) translates it. Without it each DXIL program needs a translation that was made before, in xefg_mfg_programs\vulkan, and another
// version of the dll has none. It is built in when the build is given dxil-spirv (DXIL_SPIRV_DIR, .github/actions/dxil-spirv)
#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace xvk
{
struct Program;
struct RootLayout;

bool CanTranslateDxil() noexcept;

// A program like those of the files: its bindings are the registers, SRVs from kSrvBase, UAVs from kUavBase, CBVs from kCbvBase and samplers from kSamplerBase, and the
// root signature's constants are push constants. Null: why is in error
std::unique_ptr<Program> TranslateDxil(const std::string& sha256, const void* dxil, size_t bytes, const RootLayout& root, std::string& error);
} // namespace xvk
