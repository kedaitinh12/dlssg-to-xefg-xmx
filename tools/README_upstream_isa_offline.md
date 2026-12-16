**RDNA 3 / RDNA 4 on Linux – offline register check of upstream's network port kernels (no game needed)**

This compiles upstream dlssg-to-xefg's network port kernels on your driver: the RDNA 3 coopmat version, the generic coopmat version and the dot version of the conv, U-Net, refine and upsample passes. It then reads the driver's statistics: VGPRs, spill/scratch, LDS and waves per SIMD. When it finds the mod's WMMA kernels it measures those too, so the two can be compared on the same driver. It takes 1–3 minutes. Nothing is installed and no game runs.

**Steps**
1. Extract `xefg_upstream_isa_offline.tar.gz` into any folder.
2. Open a terminal in that folder and run:
   `bash xefg_upstream_isa_offline.sh "/path/to/OptiScaler/custom/XeMFG XMX/dlssg/xefg_mfg_programs/vulkan/coopmat"`
   The path is optional. Without it, the script searches your home folder, and if it finds nothing it measures the upstream kernels only.
3. Wait for the line starting with **DECISION**.
4. Copy the DECISION line and the two "family" tables into your message, then zip and send the `upstream_isa_logs` folder.

**Notes**
- The first line of the log shows your driver and whether it has `VK_EXT_cooperative_matrix_maintenance1` (`coop_maintenance1`). Upstream's coopmat kernels need it. Without it they fail to compile; that result is useful too.
- The prebuilt tool needs glibc 2.34 and GCC 13 libraries (SteamOS, Arch, Bazzite, Fedora and Ubuntu 24.04 are fine). On older systems the script builds the tool itself if `g++` and `vulkan-headers` are installed.
- Errors are saved in `upstream_isa_logs` too, so send the folder in any case.
