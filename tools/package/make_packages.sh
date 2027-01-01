#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# The three editions of the package, each as a folder that is ready to be zipped: OptiScaler, Standalone and Full (both of them with everything). From the build's own
# package, and the files of others that fetch_others.sh has got.
# Usage: make_packages.sh <the build's package> <the files of others> <a new folder for the three>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
base=$1
others=$2
out=$3
mod="custom/XeMFG XMX/dlssg"
guide=XeMFG-Guide

if [ -e "$out" ]; then echo "$out is there already"; exit 1; fi
for f in "$mod/dlssg_to_xefg_intel_is_better.dll" "$mod/xefg_mfg_programs/build_id.txt" "$mod/LICENSE" "$mod/NOTICE.md" plugins/dlssg_to_xefg_loader.asi \
  standalone/XeMFG-Standalone64.asi standalone/XeMFG-Standalone32.asi standalone/XeMFG-Host.exe standalone/XeMFG-Standalone.ini; do
  [ -s "$base/$f" ] || { echo "The build's package has no $f"; exit 1; }
done

# guides <folder> <edition> [full]: its texts, and the file that gets NVIDIA's and Intel's dlls
guides() {
  python3 "$here/make_guides.py" "$repo" "$2" "$1/$guide" ${3:+"$3"}
  sed "s/@EDITION@/$2/; s/\$/\r/" "$here/Get-files.bat" > "$1/Get-files.bat"
  grep -q "'$2' # OptiScaler or Standalone" "$1/Get-files.bat"
}

license_amd() {
  cp "$others/amd-license.md" "$1/$guide/licenses/AMD-FSR-SDK.md"
  cp "$others/amd-others.md" "$1/$guide/licenses/AMD-FSR-SDK-third-party.md"
}

optiscaler() { # <folder> [full]
  mkdir -p "$1/plugins" "$1/$guide/licenses"
  cp -r "$base/custom" "$1/"
  cp "$base/plugins/dlssg_to_xefg_loader.asi" "$1/plugins/"
  cp "$base/standalone/XeMFG-Host.exe" "$1/$mod/" # follows the mouse for Frame Warp
  cp "$base/$mod/LICENSE" "$1/$guide/licenses/XeMFG.txt"
  guides "$1" OptiScaler "${2:-}"
}

standalone() { # <folder> [full]
  mkdir -p "$1/XeMFG-SR" "$1/$guide/licenses"
  cp -r "$base/custom" "$1/"
  for f in XeMFG-Standalone64.asi XeMFG-Standalone32.asi XeMFG-Host.exe XeMFG-Standalone.ini; do cp "$base/standalone/$f" "$1/"; done
  cp "$others/libxess.dll" "$others/libxess_dx11.dll" "$1/XeMFG-SR/"
  cp "$others/loader.dll" "$1/XeMFG-SR/amd_fidelityfx_loader_dx12.dll"
  cp "$others/upscaler.dll" "$1/XeMFG-SR/amd_fidelityfx_upscaler_dx12.dll"
  cp "$base/$mod/LICENSE" "$1/$guide/licenses/XeMFG.txt"
  license_amd "$1"
  cp "$others/xess-license.txt" "$1/$guide/licenses/Intel-XeSS.txt"
  cp "$others/xess-others.txt" "$1/$guide/licenses/Intel-XeSS-third-party.txt"
  guides "$1" Standalone "${2:-}"
}

optiscaler "$out/OptiScaler"
standalone "$out/Standalone"

# Everything: both of them, with what else of others a feature can use
full="$out/Full"
opti="$full/1-OptiScaler"
alone="$full/2-Standalone"
optiscaler "$opti" full
standalone "$alone" full

# Ray reconstruction for OptiScaler: AMD's, and OpenRR
# In a folder of their own: OptiScaler takes the first dll beside the mod's for the mod, and AMD's names come first
rr="$opti/$mod/rr"
mkdir "$rr"
cp "$others/denoiser.dll" "$rr/amd_fidelityfx_denoiser_dx12.dll"
cp "$others/upscaler.dll" "$rr/amd_fidelityfx_upscaler_dx12_rr.dll" # the name that the mod loads: src/rr/RayReconstruction.cpp
license_amd "$opti"
unzip -q "$others/openrr.zip" OpenNrRrRuntime.dll "opennr-rr/*" -d "$rr"
unzip -q "$others/openrr-gfx11.zip" "opennr-rr/*" -d "$rr"
mkdir "$opti/$guide/licenses/OpenRR"
unzip -q "$others/openrr.zip" LICENSE "*.md" -x "opennr-rr/*" -d "$opti/$guide/licenses/OpenRR"
cp "$others/openrr-source.zip" "$opti/$guide/licenses/OpenRR/openrr-0.2.4-source.zip"

# Super resolution for the standalone: FSR 4 for older Radeons, DLSS's networks on a Radeon, and Unity games
fsr4="$alone/$guide/licenses/fsr4-shader-performance-overrides"
mkdir -p "$alone/XeMFG-SR/fsr4" "$fsr4"
for card in rx7000 rx6000 igpu-rdna3 igpu-rdna2; do # the folders of src/standalone/front/FsrCards.h
  unzip -q "$others/fsr4-$card.zip" "exact/*" "lossy/*" -d "$alone/XeMFG-SR/fsr4/$card"
done
unzip -q "$others/fsr4-rx7000.zip" NOTICE.md -d "$fsr4"
unzip -q -j "$others/fsr4-shader-performance-overrides-source.zip" "fsr4-shader-performance-overrides/LICENSE" -d "$fsr4"
cp "$others/fsr4-shader-performance-overrides-source.zip" "$fsr4/source-2026-11-22.zip"
unzip -q "$others/opensr.zip" OpenSrRuntime.dll "opensr/*" "opensr-gfx11/*" "opensr-gfx103/*" -d "$alone/XeMFG-SR"
mkdir "$alone/$guide/licenses/OpenSR"
unzip -q "$others/opensr.zip" LICENSE "*.md" -x "opensr*/*" -d "$alone/$guide/licenses/OpenSR"
cp "$others/opensr-source.zip" "$alone/$guide/licenses/OpenSR/opensr-0.1.6-source.zip"
unzip -q "$others/unity-upscaler-bridge.zip" -d "$alone/UnityUpscalerBridge"
cp "$others/unity-upscaler-bridge-source.zip" "$alone/UnityUpscalerBridge/source-0.5.2.zip"

python3 "$here/make_guides.py" "$repo" Full "$full"

# Is it all there?
need() { [ -e "$1" ] || { echo "There is no $1"; exit 1; }; }
for kernels in shaders shaders-aco shaders-gfx11 aco; do need "$rr/opennr-rr/$kernels"; done
for card in rx7000 rx6000 igpu-rdna3 igpu-rdna2; do
  for kind in exact lossy; do need "$alone/XeMFG-SR/fsr4/$card/$kind/amd_fidelityfx_upscaler_dx12.dll"; done
done
for f in XeMFG-SR/{OpenSrRuntime.dll,opensr,opensr-gfx11,opensr-gfx103} UnityUpscalerBridge/UnityUpscalerBridge.{asi,ini}; do need "$alone/$f"; done
# The mod's dll is the only one beside itself
for d in "$out/OptiScaler" "$opti" "$out/Standalone" "$alone"; do [ "$(find "$d/$mod" -maxdepth 1 -iname "*.dll" -printf "%f ")" = "dlssg_to_xefg_intel_is_better.dll " ]; done
# What may not be handed on: NVIDIA's, and XeFG. Get-files.bat gets those
if find "$out" -iname "nvngx_*.dll" -o -iname "sl.*.dll" -o -iname "libxess_fg.dll" | grep .; then echo "These may not be in a package"; exit 1; fi

for edition in OptiScaler Standalone Full; do
  du -sh "$out/$edition"
  (cd "$out/$edition" && find . -maxdepth 5 -type f -not -path "*/xefg_mfg_programs/*" -not -path "*/opennr-rr/*" -not -path "*/opensr*/*" | sort)
done
