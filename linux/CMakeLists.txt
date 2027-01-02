# XeMFG for Linux: libnvidia-ngx-dlssg.so for NativeScaler, after dlssg-to-xefg-linux by FakeMichau (GPL-3.0, commit 1a0c593).
# package/fetch.sh gets what isn't in this repository into third_party
cmake_minimum_required(VERSION 3.22)
project(xemfg-linux LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

set(BUILD_NUMBER dev CACHE STRING "The release's number")
find_package(Git QUIET)
set(commit dev)
if(Git_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short HEAD WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT commit)
        set(commit dev)
    endif()
endif()

set(fetched "${CMAKE_CURRENT_SOURCE_DIR}/third_party" CACHE PATH "Where package/fetch.sh has put the other projects")
if(NOT EXISTS "${fetched}/dxil-spirv/CMakeLists.txt")
    message(FATAL_ERROR "run package/fetch.sh first")
endif()

# DXIL to SPIR-V. Only its C API, as static libraries
set(DXIL_SPIRV_CLI OFF CACHE BOOL "" FORCE)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
add_subdirectory("${fetched}/dxil-spirv" dxil-spirv EXCLUDE_FROM_ALL)

add_library(xemfg SHARED
    src/Build.cpp
    src/D3D12OnVk.cpp
    src/Exports.cpp
    src/FrameGenerator.cpp
    src/Log.cpp
    src/NetworkPort.cpp
    src/NvCuda.cpp
    src/Platform.cpp
    src/Plugin.cpp
    src/RootSignature.cpp
    src/Settings.cpp
    src/SpeedTest.cpp
    src/StockShaders.cpp
    src/Timing.cpp
    src/Weights.cpp
    src/XeFG.cpp
    "${fetched}/DirectX-Headers/src/dxguids.cpp")
target_include_directories(xemfg SYSTEM PRIVATE
    "${fetched}/DirectX-Headers/include"
    "${fetched}/DirectX-Headers/include/directx"
    "${fetched}/DirectX-Headers/include/wsl/stubs"
    "${fetched}/Vulkan-Headers/include"
    "${fetched}/dxil-spirv")
set_source_files_properties(src/Build.cpp PROPERTIES COMPILE_DEFINITIONS "BUILD_NUMBER=${BUILD_NUMBER};BUILD_COMMIT=${commit}")
# -fno-gnu-unique: such symbols are one for the process, whatever the version script says
target_compile_options(xemfg PRIVATE -Wall -Wextra -Wno-missing-field-initializers -Wno-unused-parameter -Wno-unknown-pragmas
    $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
target_link_libraries(xemfg PRIVATE dxil-spirv-c-static ${CMAKE_DL_LIBS})
# Of the system it only takes glibc: games bring their own libstdc++, and distributions have older ones. Nothing but the exports is visible,
# games with DLSS can have functions with the same names
target_link_options(xemfg PRIVATE -static-libstdc++ -static-libgcc
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map" -Wl,-Bsymbolic -Wl,-z,nodelete -Wl,--no-undefined -Wl,--gc-sections)
set_target_properties(xemfg PROPERTIES OUTPUT_NAME nvidia-ngx-dlssg LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/exports.map")

# The library's frames against a scene that is known, without a game: see tests/frames.cpp
add_executable(frames EXCLUDE_FROM_ALL tests/frames.cpp)
target_include_directories(frames SYSTEM PRIVATE "${fetched}/Vulkan-Headers/include")
target_link_libraries(frames PRIVATE ${CMAKE_DL_LIBS})
