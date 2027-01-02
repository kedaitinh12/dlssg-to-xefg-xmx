#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# The two editions of the package, each as a folder that is ready to be zipped: OptiScaler and Standalone. Each has everything that its features can use. From the build's
# own package, and the files of others that fetch_others.sh has got.
# Usage: make_packages.sh <the build's package> <the files of others> <a new folder for the two>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
base=$1
others=$2
out=$3
mod="custom/XeMFG XMX/dlssg"
guide=XeMFG-Guide

if [ -e "$out" ]; then echo "$out is there already"; exit 1; fi
for f in "$mod/dlssg_to_xefg_intel_is_better.dll" "$mod/xefg_mfg_programs/build_id.txt" "$mod/LICENSE" "$mod/NOTICE.md" "$mod/languages/vi.po" "$mod/languages/template.pot" "$mod/languages/README.txt" plugins/dlssg_to_xefg_loader.asi \
  standalone/XeMFG-Standalone64.asi standalone/XeMFG-Standalone32.asi standalone/XeMFG-Host.exe standalone/XeMFG-Standalone.ini; do
  [ -s "$base/$f" ] || { echo "The build's package has no $f"; exit 1; }
done

# What both have: the mod, the guides, the licenses, the file that gets NVIDIA's and Intel's dlls, and the one that puts it all into a game
start() { # <folder> <edition>
  mkdir -p "$1/$guide/licenses"
  cp -r "$base/custom" "$1/"
  cp "$base/$mod/LICENSE" "$1/$guide/licenses/XeMFG.txt"
  cp "$others/amd-license.md" "$1/$guide/licenses/AMD-FSR-SDK.md"
  cp "$others/amd-others.md" "$1/$guide/licenses/AMD-FSR-SDK-third-party.md"
  python3 "$here/make_guides.py" "$repo" "$2" "$1/$guide"
  for bat in Get-files.bat Setup.bat; do
    sed "s/@EDITION@/$2/; s/\$/\r/" "$here/$bat" > "$1/$bat"
    grep -q "'$2' # OptiScaler or Standalone" "$1/$bat"
  done
  sed "s/@EDITION@/$2/" "$here/Get-files.sh" > "$1/Get-files.sh" # the same for Linux
  grep -q "^edition='$2' # OptiScaler or Standalone" "$1/Get-files.sh"
  chmod +x "$1/Get-files.sh"
}

# One of the two for Intel's Arc graphics, in a folder of its own
arc() { # <its name> <SHA-256> <folder> <the package>
  mkdir -p "$3"
  7z x -y -bso0 -bsp0 "-o$3" "$others/arc-${1%.dll}.7z" "$1"
  echo "$2  $3/$1" | sha256sum -c --quiet
  cp "$others/arc-readme.md" "$4/$guide/licenses/Intel-Arc-files.md"
}

opti="$out/OptiScaler"
start "$opti" OptiScaler
mkdir "$opti/plugins"
cp "$base/plugins/dlssg_to_xefg_loader.asi" "$opti/plugins/"
cp "$base/standalone/XeMFG-Host.exe" "$opti/$mod/" # follows the mouse for Frame Warp

# Ray reconstruction: AMD's, and OpenRR. In a folder of their own: OptiScaler takes the first dll beside the mod's for the mod, and AMD's names come first
rr="$opti/$mod/rr"
mkdir "$rr"
cp "$others/denoiser.dll" "$rr/amd_fidelityfx_denoiser_dx12.dll"
cp "$others/upscaler.dll" "$rr/amd_fidelityfx_upscaler_dx12_rr.dll" # the name that the mod loads: src/rr/RayReconstruction.cpp
unzip -q "$others/openrr.zip" OpenNrRrRuntime.dll "opennr-rr/*" -d "$rr"
unzip -q "$others/openrr-gfx11.zip" "opennr-rr/*" -d "$rr"
mkdir "$opti/$guide/licenses/OpenRR"
unzip -q "$others/openrr.zip" LICENSE "*.md" -x "opennr-rr/*" -d "$opti/$guide/licenses/OpenRR"
cp "$others/openrr-source.zip" "$opti/$guide/licenses/OpenRR/openrr-0.2.4-source.zip"

# For Intel's Arc graphics. Not in the folder custom: OptiScaler takes the first dll for ray reconstruction there on every card that isn't NVIDIA's, and a Radeon can't
# run this one. Get-files.bat puts them there
arc nvngx.dll 1ab360a3b5657d00316a327fc13416bd6218ae2014a199993eb11309e1061c00 "$opti/Intel-Arc/dlss" "$opti"
arc nvngx_dlssd.dll 76d1da665747562496e1d14fbeae07d06cad78ce27a88c2238199e83e27c52e7 "$opti/Intel-Arc/dlssd" "$opti"

alone="$out/Standalone"
start "$alone" Standalone
for f in XeMFG-Standalone64.asi XeMFG-Standalone32.asi XeMFG-Host.exe XeMFG-Standalone.ini; do cp "$base/standalone/$f" "$alone/"; done

# Super resolution: XeSS, FSR, FSR 4 for older Radeons, DLSS's networks on a Radeon, quicker ones for RTX 40 and 50, and Unity games
sr="$alone/XeMFG-SR"
mkdir "$sr" "$sr/fsr4"
cp "$others/libxess.dll" "$others/libxess_dx11.dll" "$sr/"
cp "$others/xess-license.txt" "$alone/$guide/licenses/Intel-XeSS.txt"
cp "$others/xess-others.txt" "$alone/$guide/licenses/Intel-XeSS-third-party.txt"
cp "$others/loader.dll" "$sr/amd_fidelityfx_loader_dx12.dll"
cp "$others/upscaler.dll" "$sr/amd_fidelityfx_upscaler_dx12.dll"
for card in rx7000 rx6000 igpu-rdna3 igpu-rdna2; do # the folders of src/standalone/front/FsrCards.h
  unzip -q "$others/fsr4-$card.zip" "exact/*" "lossy/*" -d "$sr/fsr4/$card"
done
fsr4="$alone/$guide/licenses/fsr4-shader-performance-overrides"
mkdir "$fsr4"
unzip -q "$others/fsr4-rx7000.zip" NOTICE.md -d "$fsr4"
unzip -q -j "$others/fsr4-shader-performance-overrides-source.zip" "fsr4-shader-performance-overrides/LICENSE" -d "$fsr4"
cp "$others/fsr4-shader-performance-overrides-source.zip" "$fsr4/source-2026-11-22.zip"
unzip -q "$others/opensr.zip" OpenSrRuntime.dll "opensr/*" "opensr-gfx11/*" "opensr-gfx103/*" -d "$sr"
mkdir "$alone/$guide/licenses/OpenSR"
unzip -q "$others/opensr.zip" LICENSE "*.md" -d "$alone/$guide/licenses/OpenSR"
cp "$others/opensr-source.zip" "$alone/$guide/licenses/OpenSR/opensr-0.1.6-source.zip"
arc nvngx.dll 1ab360a3b5657d00316a327fc13416bd6218ae2014a199993eb11309e1061c00 "$sr/arc" "$alone" # taken on Intel's cards with matrix units only (FsrCards.h)
unzip -q "$others/odd-dlss.zip" nvngx.dll -d "$sr/odd-dlss" # not beside nvngx_dlss.dll: there it would be taken on every card (UpscalerDlss.cpp)
mkdir "$alone/$guide/licenses/Odd-DLSS"
unzip -q -j "$others/odd-dlss-source.zip" odd-dlss/LICENSE -d "$alone/$guide/licenses/Odd-DLSS"
unzip -q "$others/unity-upscaler-bridge.zip" -d "$alone/UnityUpscalerBridge"
cp "$others/unity-upscaler-bridge-source.zip" "$alone/UnityUpscalerBridge/source-0.5.2.zip"

# Is it all there?
need() { [ -e "$1" ] || { echo "There is no $1"; exit 1; }; }
for kernels in shaders shaders-aco shaders-gfx11 aco; do need "$rr/opennr-rr/$kernels"; done
for card in rx7000 rx6000 igpu-rdna3 igpu-rdna2; do
  for kind in exact lossy; do need "$sr/fsr4/$card/$kind/amd_fidelityfx_upscaler_dx12.dll"; done
done
for f in XeMFG-SR/{OpenSrRuntime.dll,opensr,opensr-gfx11,opensr-gfx103,odd-dlss/nvngx.dll,arc/nvngx.dll} UnityUpscalerBridge/UnityUpscalerBridge.{asi,ini}; do need "$alone/$f"; done
# The mod's dll is the only one beside itself
for d in "$opti" "$alone"; do [ "$(find "$d/$mod" -maxdepth 1 -iname "*.dll" -printf "%f ")" = "dlssg_to_xefg_intel_is_better.dll " ]; done
for f in dlss/nvngx.dll dlssd/nvngx_dlssd.dll; do need "$opti/Intel-Arc/$f"; done
# What may not be handed on: NVIDIA's, and XeFG. Get-files.bat gets those. The one for Arc graphics has the name of NVIDIA's for OptiScaler, and arc() has compared its hash
if find "$out" -iname "nvngx_*.dll" -o -iname "sl.*.dll" -o -iname "libxess_fg.dll" | grep -vxF "$opti/Intel-Arc/dlssd/nvngx_dlssd.dll" | grep .; then echo "These may not be in a package"; exit 1; fi

# By this Setup.bat knows which files are the package's own, and whether one is missing or not whole
list=$(mktemp)
for edition in OptiScaler Standalone; do
  (cd "$out/$edition" && find . -type f -printf '%s\t%P\r\n' | LC_ALL=C sort -t "$(printf '\t')" -k 2 | tr / '\\' > "$list" && cp "$list" "$guide/files.txt")
done

for edition in OptiScaler Standalone; do
  du -sh "$out/$edition"
  (cd "$out/$edition" && find . -maxdepth 5 -type f -not -path "*/xefg_mfg_programs/*" -not -path "*/opennr-rr/*" -not -path "*/opensr*/*" | sort)
done
