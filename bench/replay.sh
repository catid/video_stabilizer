#!/bin/bash
set -eu -o pipefail
exe=$1
out=$2
mode=$3
export VSTAB_FORMAT=${VSTAB_FORMAT:-bgr24}
case $VSTAB_FORMAT in bgr24|nv12|rgba) ;; *) exit 2;; esac
mkdir -p "$out"
echo 'clip,robust,frames,misses,borders,maxbyte,pyramid_us,key_us,phase_us,solve_us,smooth_us,warp_us,total_us,storage' >"$out/stages.csv"
if [[ $exe == *cuda_bench ]]; then
    echo 'clip,robust,frames,misses,borders,maxbyte,frames_over_one,sync_pcie_us' >"$out/stages.csv"
fi
for pair in safe_first_short_flight:2277 example:10800 road_skip:19667 safe_second_short_flight:6691 test:9203; do
    name=${pair%:*}
    n=${pair#*:}
    ffmpeg -nostdin -loglevel error -threads 1 -filter_threads 1 -i "$name.mp4" -an -pix_fmt "$VSTAB_FORMAT" -threads 1 -f rawvideo - |
      "$exe" "$mode" "$n" "$name" > "$out/$name.csv" 2>> "$out/stages.csv"
    tail -1 "$out/stages.csv"
done
