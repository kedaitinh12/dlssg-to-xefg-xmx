#!/bin/bash
# fetch.sh [folder]: the other projects that the library is built with, at the commits that it was written for. By default into third_party
set -euo pipefail
to=${1:-$(dirname "$(dirname "$(readlink -f "$0")")")/third_party}
get() {
    local folder=$to/$1 url=$2 commit=$3
    if [ "$(git -C "$folder" rev-parse HEAD 2> /dev/null)" = "$commit" ] && [ "$(git -C "$folder" rev-parse --show-toplevel)" = "$(readlink -f "$folder")" ]; then return; fi
    rm -rf "$folder"; mkdir -p "$folder"
    git -C "$folder" init -q
    git -C "$folder" fetch -q --depth 1 "$url" "$commit"
    git -C "$folder" checkout -q FETCH_HEAD
    echo "$1 $commit"
}
get DirectX-Headers https://github.com/microsoft/DirectX-Headers.git 6064ae312901a77e8700e84a2341470d050fcbca
get Vulkan-Headers https://github.com/KhronosGroup/Vulkan-Headers.git e3b1eec08173d6b825cd3ac88c885a63b621504a
get dxil-spirv https://github.com/HansKristian-Work/dxil-spirv.git 7ce4a2d2aae92fd4a078c10a59178bafa0668af0
git -C "$to/dxil-spirv" submodule update -q --init --depth 1 third_party/spirv-headers subprojects/dxbc-spirv
