#!/usr/bin/env bash
# The compiler of the ACO kernels: Mesa 26.3.2's Vulkan driver for AMD, patched by patch_mesa.py. Mesa's stand-in for the
# kernel's driver (drm-shim) is built with it, so that it needs no graphics card.
#
# usage: BuildMesa.sh <empty folder>. On Ubuntu 24.04 with: meson >= 1.5 (pip), ninja-build glslang-tools spirv-tools libvulkan-dev python3-mako
# python3-yaml python3-msgpack libdrm-dev bison flex pkg-config libexpat1-dev zlib1g-dev libzstd-dev libelf-dev libudev-dev clang llvm
#
# The source is Mesa's release. Ubuntu's own package is made of the same file, which is asked for where Mesa's archive can't be reached
set -eu
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$1"
cd "$1"
sum=a517285df253e605b5f5cb3ed600c2b2d44540e32ce46aa118d244bec89b103d
for url in https://archive.mesa3d.org/mesa-26.3.2.tar.xz http://archive.ubuntu.com/ubuntu/pool/main/m/mesa/mesa_26.3.2.orig.tar.xz; do
	[ -f mesa.tar.xz ] || curl -fsSL --retry 5 --retry-delay 5 -o mesa.tar.xz "$url" || rm -f mesa.tar.xz
	if [ -f mesa.tar.xz ] && ! echo "$sum  mesa.tar.xz" | sha256sum -c --quiet; then
		rm -f mesa.tar.xz
	elif [ -f mesa.tar.xz ]; then
		echo "Mesa's source: $url" && break
	fi
done
[ -f mesa.tar.xz ] || { echo "Mesa's source isn't there, or isn't the one that is expected" >&2; exit 1; }
mkdir mesa
tar xJf mesa.tar.xz -C mesa --strip-components=1
python3 -I "$here/patch_mesa.py" "$PWD/mesa"
cd mesa
meson setup build -Dvulkan-drivers=amd -Dgallium-drivers= -Dllvm=disabled -Dplatforms= -Dglx=disabled -Degl=disabled \
	-Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dvideo-codecs= -Dtools=drm-shim -Dbuildtype=release
ninja -C build src/amd/vulkan/libvulkan_radeon.so src/amd/drm-shim/libamdgpu_noop_drm_shim.so
