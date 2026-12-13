#!/bin/bash
# The A16 measurement in one go: each stage into its own folder, then one archive to send back.
# Read REQUEST.md first.  Run from anywhere:  nohup bash /path/to/run_all.sh > a16-round14.out 2>&1 &
# It uses the files beside it (a16_ab.py, engine-*.tar.gz), wherever that folder is.
#
# Settings (environment variables, the defaults fit the box this was written for):
#   D        the host folder mounted as /data in the container.  It has no default in the repo: set it, or put a line
#            D=/path/to/Strata-data into a file site.env beside this script (git ignores that file)
#   CT       the container that runs the server
#   CFG      the run config the container reads (host path)
#   OUT      where the stage folders and the archive go (must be inside D)
#   PY       the Python that runs the harness (3.6 or newer, standard library only)
#   STAGES   which stages, in order (default: moe; earlier rounds: split prof best solo, screen stack, real, load, head, dense)
#
# Stopping: kill this script's process (kill PID, not kill -9).  The running stage puts the original config back and
# restarts the container, and no further stage starts.  Run the script again to go on: every stage resumes where it
# stopped (finished arms are kept, failed ones run again).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -z "${D:-}" ] && [ -f "$HERE/site.env" ]; then . "$HERE/site.env"; fi
if [ -z "${D:-}" ]; then
    echo "D is not set: the host folder that the container mounts as /data.  Set D=..., or write D=... into $HERE/site.env"
    exit 1
fi
CT=${CT:-strata-latest-qwen4}
CFG=${CFG:-$D/qwen4-35b-a3b-a16.json}
OUT=${OUT:-$D/a16-round14}
PY=${PY:-python3}
STAGES=${STAGES:-"moe"}
H="$HERE/a16_ab.py"

# the DFlash2 draft model, if it was copied beside this script: to where the container sees it
for f in "$(dirname "$H")"/*.pack; do
    [ -f "$f" ] || continue
    mkdir -p "$D/dflash2"
    to="$D/dflash2/$(basename "$f")"
    if ! cmp -s "$f" "$to"; then cp "$f" "$to.part" && mv -f "$to.part" "$to"; fi
done

# the patched engines, if their archives were copied beside this script: the same
for E in "$(dirname "$H")"/engine-*.tar.gz; do
    [ -f "$E" ] || continue
    to="$D/$(basename "$E" .tar.gz)"
    [ -f "$to/SHA256SUMS" ] && (cd "$to" && sha256sum -c --quiet SHA256SUMS >/dev/null 2>&1) && continue   # there already, may be running
    mkdir -p "$to" && tar -xzf "$E" -C "$to" || exit 1
    # an archive without the CUDA libraries (they are 480 MB and did not change): take them from an engine that is already here
    while read -r sum name; do
        name=${name#\*}
        [ -f "$to/$name" ] && continue
        for from in "$D"/engine-*/; do
            [ -f "$from$name" ] && [ "$(sha256sum < "$from$name" | cut -d' ' -f1)" = "$sum" ] || continue
            cp "$from$name" "$to/$name.part" && mv -f "$to/$name.part" "$to/$name" && echo "[run_all] $name taken from $from" && break
        done
        [ -f "$to/$name" ] || { echo "$name is not in $E and in no engine folder of $D: ask for the full archive"; exit 1; }
    done < "$to/SHA256SUMS"
    (cd "$to" && sha256sum -c --quiet SHA256SUMS) || { echo "the files of $E are damaged: copy the archive again"; exit 1; }
done

child=""
stop=0
on_stop() {
    stop=1
    echo "[run_all $(date +%T)] stop asked: the running stage restores the config, no further stage starts"
    [ -n "$child" ] && kill -TERM "$child" 2>/dev/null
}
trap on_stop TERM INT HUP

mkdir -p "$OUT" || exit 1
echo "[run_all $(date +%T)] stages: $STAGES -> $OUT"
for st in $STAGES; do
    [ "$stop" = 1 ] && break
    case "$st" in
        prof) rounds=1 ;;
        *) rounds=2 ;;
    esac
    extra=""
    load=2400
    case "$st" in
        prof|best) extra="--best-from $OUT/split" ;;
        screen) extra="--reps 2" ;;
        real) extra="--long" ;;
        load) extra="--long --streams 4,3,2" ;;
        head|dense) extra="--long --streams 4,2 --sample" ;;
        # a start takes about a minute here: 15 minutes is a start that hangs, and two of them in a row end the run
        moe) extra="--long --streams 4,2 --sample --stop-after-failed-starts 2"; load=900 ;;
        stack) extra="--reps 2 --stack-from $OUT/screen" ;;
    esac
    mkdir -p "$OUT/$st"
    echo "[run_all $(date +%T)] stage $st ($rounds rounds) -> $OUT/$st"
    "$PY" "$H" --config "$CFG" --container "$CT" --map "/data=$D" --out "$OUT/$st" --stage "$st" --rounds "$rounds" \
        --load-timeout "$load" --max-tokens 256 --resume $extra >> "$OUT/$st/console.out" 2>&1 &
    child=$!
    wait "$child"
    rc=$?
    # wait returns early when a signal arrives: wait again for the harness to finish its restore
    while kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done
    child=""
    echo "[run_all $(date +%T)] stage $st finished (exit $rc)"
done
folders=""
for st in $STAGES; do folders="$folders $OUT/$st"; done
"$PY" "$H" --pack "$OUT/a16-results.tar.gz" $folders \
    && echo "[run_all $(date +%T)] send back: $OUT/a16-results.tar.gz"
