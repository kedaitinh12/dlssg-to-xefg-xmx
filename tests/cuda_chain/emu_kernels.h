// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <string>

struct EmuKernel
{
    uint32_t arguments = 0;   // of 8 bytes
    std::function<void(const uint64_t*)> thread;
};
using EmuKernels = std::map<std::string, EmuKernel>;
const EmuKernels& Kernels75();
const EmuKernels& Kernels86();
const EmuKernels& Kernels120();
