#!/bin/bash
# frames.sh FRAMES LIBRARY [validate]: the runs of frames.cpp that the build has to pass. validate: through Vulkan's validation layers, a few of them
set -uo pipefail
frames=$1 library=$2 validate=${3-}
failed=0
run() {
    local most=$1; shift
    local variables=(); while [[ ${1-} == *=* ]]; do variables+=("$1"); shift; done
    echo "== ${variables[*]} $*"
    local output; output=$(timeout 600 env "${variables[@]}" "$frames" "$library" "$@" -atmost "$most" 2>&1); local code=$?
    tail -1 <<< "$output"
    if [ $code != 0 ]; then echo "$output" | tail -40; failed=1; fi
    if [ -n "$validate" ] && grep -q "Validation Error\|VUID-" <<< "$output"; then echo "$output" | grep "VUID-\|Validation Error" | sort | uniq -c | sort -rn | head -20; failed=1; fi
}
if [ -n "$validate" ]; then
    export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
    for model in 18 16; do
        run 8 DLSSG_TO_XEFG_MODEL=$model -size 320x180 -frames 3
        run 8 DLSSG_TO_XEFG_MODEL=$model -size 320x180 -frames 2 -bits 10 -inverted
        run 15 DLSSG_TO_XEFG_MODEL=$model -size 320x180 -frames 2 -hudless
        run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_VARIANT=5 -size 320x180 -frames 1 -warm 20
    done
else
    for model in 18 16; do
        for stock in 0 1; do
            run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 1
            run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 3
            run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 3 -bits 10
            run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 5
            run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 2 -inverted
            run 15 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 2 -hudless
        done
        # The library's kernels on int8 dot products in the place of XeFG's shaders: every texel has to be the same
        file=$(mktemp)
        # Where the kernels are made for the first time that takes longer than the runs behind it wait. Mesa keeps them
        run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_VARIANT=5 -size 320x180 -frames 2 -warm 60
        for size in 320x180 500x300; do
            run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_VARIANT=0 -size $size -frames 2 -warm 20 -save "$file"
            run 8 DLSSG_TO_XEFG_MODEL=$model DLSSG_TO_XEFG_VARIANT=5 -size $size -frames 2 -warm 20 -against "$file" -same
            grep "on the port's kernels" "$(dirname "$library")/XeMFG.log" || { echo "no kernel of the library's ran"; tail -40 "$(dirname "$library")/XeMFG.log"; failed=1; }
        done
        rm -f "$file"
        run 8 DLSSG_TO_XEFG_MODEL=$model -size 640x360 -frames 3
    done
fi
exit $failed
