#!/bin/sh
# Build the CUDA engine for a 4x A16 server (sm_86, CUDA 12.1) from this source tree.  It needs no network.
# These are the options that every engine of rounds 8 to 14 was built with.
#
# It needs the CUDA 12.1 toolkit (nvcc), g++, cmake 3.24 or newer, and ninja or make.  Two ways to run it:
#
#   inside a container or on a machine that has them:
#       sh tools/a16/build_engine.sh /path/to/work
#   on a host with podman, in an image that has them (the source is mounted read-only, the network is off):
#       IMAGE=localhost/strata:a16-cuda12 sh tools/a16/build_engine.sh /path/to/work
#
# It writes /path/to/work/build (the object files: keep them and the next build compiles only what changed) and
# /path/to/work/engine-<engine version>-<LABEL> with strata, the CUDA libraries it loads, BUILD.json and SHA256SUMS.
# It changes no config and stops no server.
#
#   LABEL     the end of the folder's name (default a16)
#   J         compile jobs (default: half of the processors, at most 32)
#   TOOLS     a folder with bin/cmake and bin/ninja, for an image that has none (default: buildtools beside the source)
#   CUDA_LIB  where the CUDA libraries are (default /usr/local/cuda/lib64)
set -eu
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${1:?give the work folder: sh build_engine.sh /path/to/work}"
LABEL="${LABEL:-a16}"
CUDA_LIB="${CUDA_LIB:-/usr/local/cuda/lib64}"
if [ -z "${TOOLS:-}" ] && [ -x "$REPO/../buildtools/bin/cmake" ]; then TOOLS="$(cd "$REPO/../buildtools" && pwd)"; fi
TOOLS="${TOOLS:-}"

if [ -n "${IMAGE:-}" ]; then          # on the host: the same script again, inside the image
    mkdir -p "$WORK"
    WORK="$(cd "$WORK" && pwd)"
    set -- podman run --rm --network none --security-opt label=disable --entrypoint sh \
        -v "$REPO":/repo:ro -v "$WORK":/work -e LABEL="$LABEL" -e J="${J:-}" -e CUDA_LIB="$CUDA_LIB"
    if [ -n "$TOOLS" ]; then set -- "$@" -v "$TOOLS":/tools:ro -e TOOLS=/tools; fi
    echo "building in $IMAGE; the work folder is $WORK"
    exec "$@" "$IMAGE" /repo/tools/a16/build_engine.sh /work
fi

if [ -n "$TOOLS" ]; then PATH="$TOOLS/bin:$PATH"; export PATH; fi
GEN=Ninja
command -v ninja >/dev/null 2>&1 || GEN="Unix Makefiles"
miss=""
for t in cmake g++ nvcc sha256sum ldd; do command -v "$t" >/dev/null 2>&1 || miss="$miss $t"; done
[ "$GEN" = Ninja ] || command -v make >/dev/null 2>&1 || miss="$miss ninja-or-make"
if [ -n "$miss" ]; then echo "not found here:$miss.  Nothing was built."; exit 1; fi
cmake --version | awk 'NR==1 { split($3, v, "."); exit !(v[1] > 3 || (v[1] == 3 && v[2] >= 24)) }' || {
    echo "cmake is $(cmake --version | sed -n 1p): 3.24 or newer is needed.  Nothing was built."; exit 1; }
VER="$(sed -n 's/^project(strata VERSION \([0-9.]*\).*/\1/p' "$REPO/engine/CMakeLists.txt")"
[ -n "$VER" ] || { echo "no engine version in $REPO/engine/CMakeLists.txt"; exit 1; }
OUT="$WORK/engine-$VER-$LABEL"
if [ -e "$OUT" ]; then echo "$OUT is there already: remove it or choose another LABEL.  Nothing was built."; exit 1; fi
if [ -z "${J:-}" ]; then
    J="$(( $(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2) / 2 ))"
    [ "$J" -ge 1 ] || J=1
    [ "$J" -le 32 ] || J=32
fi
echo "engine $VER, label $LABEL, $J jobs, $GEN, $(cmake --version | sed -n 1p), $(nvcc --version | sed -n '$p')"

mkdir -p "$WORK/build"
cmake -G "$GEN" -S "$REPO/engine" -B "$WORK/build" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_TESTS=OFF -DSTRATA_EXPERIMENTAL_SM60=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON \
    -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_GEOMETRY=q4_lite \
    "-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual"
cmake --build "$WORK/build" --target strata -j "$J"

# the engine folder: the program and the CUDA libraries it loads, taken from this toolkit
P="$OUT.part"
rm -rf "$P"
mkdir -p "$P"
cp "$WORK/build/strata" "$P/"
CUDA_REAL="$(readlink -f "$CUDA_LIB")"
LD_LIBRARY_PATH="$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$WORK/build/strata" | awk '$3 ~ /^\// { print $1, $3 }' |
while read -r name path; do
    case "$(readlink -f "$path")" in "$CUDA_REAL"/*) cp -L "$path" "$P/$name" ;; esac
done
ls "$P"/libcudart.so.* >/dev/null 2>&1 || { echo "no CUDA library of the engine was found under $CUDA_LIB"; exit 1; }
said="$(LD_LIBRARY_PATH="$P" "$P/strata" --version 2>&1 | sed -n 1p)"
[ "$said" = "strata $VER" ] || { echo "the new program does not start: $said"; exit 1; }
SRC="$(sed -n 1p "$REPO/A16-SOURCE.txt" 2>/dev/null || true)"
[ -n "$SRC" ] || SRC="$(git -C "$REPO" rev-parse --short=12 HEAD 2>/dev/null || echo "not recorded")"
SRC="$(printf '%s' "$SRC" | tr -d '"\\')"
cat > "$P/BUILD.json" <<EOF
{
 "version": "$VER",
 "source": "offline a16 build with tools/a16/build_engine.sh: $SRC",
 "label": "$LABEL",
 "archs": "86",
 "cuda": "$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')",
 "portable": true,
 "geometry": "q4_lite"
}
EOF
(cd "$P" && sha256sum BUILD.json strata lib*.so* > SHA256SUMS)
mv "$P" "$OUT"
echo
echo "built: $OUT"
ls -l "$OUT" | awk 'NR > 1 { printf "  %10.1f MB  %s\n", $5 / 1e6, $9 }'
echo "It is in no config yet.  To use it, put the folder into the server's data folder and name it to split_on.py:"
echo "  ENGINE=engine-$VER-$LABEL python3 tools/a16/split_on.py        (shows the change; add 'on' to write it)"
