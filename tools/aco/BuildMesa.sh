#!/usr/bin/env bash
# The compiler of the ACO kernels: Mesa 25.2.8's Vulkan driver for AMD, patched by patch_mesa.py. It needs no graphics card.
#
# usage: BuildMesa.sh <empty folder>. On Ubuntu 24.04 with: meson >= 1.4 (pip), ninja-build glslang-tools spirv-tools libvulkan-dev python3-mako
# python3-yaml python3-msgpack libdrm-dev bison flex pkg-config libexpat1-dev zlib1g-dev libzstd-dev libelf-dev libudev-dev clang llvm
#
# The source is the one that Ubuntu's own package is made of, unchanged from Mesa's release
set -eu
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$1"
cd "$1"
sum=097842f3e49d996868b38688db87b006f7d4541e93ce86d2f341d8b3e7be7c93
for url in http://archive.ubuntu.com/ubuntu/pool/main/m/mesa/mesa_25.2.8.orig.tar.xz https://archive.mesa3d.org/mesa-25.2.8.tar.xz; do
	[ -f mesa.tar.xz ] || curl -fsSL --retry 5 --retry-delay 5 -o mesa.tar.xz "$url" || rm -f mesa.tar.xz
	if [ -f mesa.tar.xz ] && ! echo "$sum  mesa.tar.xz" | sha256sum -c --quiet; then
		rm -f mesa.tar.xz
	fi
done
[ -f mesa.tar.xz ] || { echo "Mesa's source isn't there, or isn't the one that is expected" >&2; exit 1; }
mkdir mesa
tar xJf mesa.tar.xz -C mesa --strip-components=1
python3 -I "$here/patch_mesa.py" "$PWD/mesa"
cd mesa
meson setup build -Dvulkan-drivers=amd -Dgallium-drivers= -Dllvm=disabled -Dplatforms= -Dglx=disabled -Degl=disabled \
	-Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dvideo-codecs= -Dbuildtype=release
ninja -C build src/amd/vulkan/libvulkan_radeon.so
