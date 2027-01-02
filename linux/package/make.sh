#!/bin/bash
# make.sh [build number]: builds the library and puts bin/XeMFG-Linux[-number].zip together, whose content goes into NativeScaler's folder.
# What it's built with is fetched first (fetch.sh), into FETCHED if that is set
set -euo pipefail
root=$(dirname "$(dirname "$(readlink -f "$0")")"); number=${1-}; build=$root/bin/build
# The newest glibc that may be asked for, the same as NativeScaler's
glibc=2.38

fetched=${FETCHED:-$root/third_party}
"$root/package/fetch.sh" "$fetched"
cmake -S "$root" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_NUMBER="${number:-dev}" -Dfetched="$fetched" > /dev/null
cmake --build "$build"
library=$build/libnvidia-ngx-dlssg.so

needed=$(readelf -dW "$library" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
if others=$(grep -vE '^(libc|libm|libdl|libpthread|ld-linux-x86-64)\.so\.[0-9]+$' <<< "$needed"); then
    echo "make: it needs more than glibc: $others" >&2; exit 1
fi
newest=$(readelf --dyn-syms -W "$library" | grep -oP 'GLIBC_\K[0-9.]+' | sort -Vu | tail -1)
if [ "$(printf '%s\n' "$newest" "$glibc" | sort -V | tail -1)" != "$glibc" ]; then
    echo "make: it needs glibc $newest, $glibc is the limit. Build it on an older distribution" >&2; exit 1
fi
if visible=$(readelf --dyn-syms -W "$library" | awk '$5 != "LOCAL" && $7 ~ /^[0-9]+$/ { print $8 }' | grep -vE '^(NVSDK_NGX_.*|OptiPluginInit)$'); then
    echo "make: these symbols are visible: $visible" >&2; exit 1
fi

work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
folder=$work/custom/XeMFG; mkdir -p "$folder/dlssg"
strip -o "$folder/dlssg/libnvidia-ngx-dlssg.so" "$library"
cp "$root/package/vulkan_requirements.ini" "$folder/dlssg/"
python3 "$root/package/programs.py" "$folder/dlssg/xefg_mfg_programs" "$root/bin"
cp "$root/../LICENSE" "$root/NOTICE.md" "$root/README.md" "$folder/"
cp "$root/third_party/zstd/LICENSE" "$folder/LICENSE.zstd"
cp "$root/../third_party/dxil_spirv/LICENSE.txt" "$folder/LICENSE.dxil-spirv"
sed "s/@EDITION@/Linux/" "$root/../tools/package/Get-files.sh" > "$work/Get-files.sh" # for libxess_fg.dll, which isn't in the package
chmod +x "$work/Get-files.sh"
zip=$root/bin/XeMFG-Linux${number:+-$number}.zip; rm -f "$zip"
(cd "$work" && python3 -m zipfile -c "$zip" custom Get-files.sh)
echo "$zip, needs glibc $newest"
