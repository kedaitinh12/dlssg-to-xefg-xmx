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
    run 6 -size 320x180 -frames 3
    run 6 -size 320x180 -frames 2 -bits 10 -inverted
    run 15 -size 320x180 -frames 2 -hudless
else
    for stock in 0 1; do
        run 6 DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 1
        run 6 DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 3
        run 6 DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 3 -bits 10
        run 6 DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 5
        run 6 DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 2 -inverted
        run 15 DLSSG_TO_XEFG_STOCK=$stock -size 320x180 -frames 2 -hudless
    done
    run 6 -size 640x360 -frames 3
fi
exit $failed
