#!/usr/bin/env bash
# Read-only facts for the A16 decode work.  No root, no network, no installs, changes nothing on the box.
#
#   bash tools/a16/collect.sh /path/to/strata-qwen4.json [/path/to/engine.log]  > a16-facts.txt 2>&1
#
# Arg 1: the run config the server uses today.  Arg 2 (optional): its engine log, if the config has no "log" key.
# API keys in the config are masked.  Send back a16-facts.txt.
set -u
CFG="${1:-}"
LOG="${2:-}"
sec() { printf '\n===== %s =====\n' "$1"; }
run() { printf '$ %s\n' "$*"; timeout 60 "$@" 2>&1 | head -n 400; }

sec "host"
run uname -a
run cat /etc/redhat-release
run lscpu
command -v numactl >/dev/null && run numactl -H
run free -g
run ulimit -a
for f in /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag; do
    printf '%s: ' "$f"; cat "$f" 2>&1
done
for p in python3 python3.6 python3.8 python3.9 python3.10 python3.11 python3.12; do
    command -v "$p" >/dev/null && printf '%s -> %s\n' "$p" "$("$p" --version 2>&1)"
done

sec "gpus"
run nvidia-smi
run nvidia-smi -L
run nvidia-smi topo -m
run nvidia-smi topo -p2p r
run nvidia-smi topo -p2p w
run nvidia-smi --query-gpu=index,pci.bus_id,name,memory.total,memory.used,clocks.max.sm,clocks.max.mem,clocks.sm,clocks.mem,power.limit,pstate,pcie.link.gen.current,pcie.link.width.current,compute_mode,persistence_mode --format=csv
run nvidia-smi -q -d CLOCK,PERFORMANCE,POWER
command -v nvcc >/dev/null && run nvcc --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>} CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-<unset>}"

sec "run config"
if [ -n "$CFG" ] && [ -f "$CFG" ]; then
    # mask anything that looks like a key or token
    sed -E 's/("(api_key|key|token|password)"[[:space:]]*:[[:space:]]*")[^"]*"/\1***"/Ig' "$CFG"
    PY=$(command -v python3)
    EXE=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("exe",""))' "$CFG" 2>/dev/null)
    CWD=$("$PY" -c 'import json,sys,os; c=json.load(open(sys.argv[1])); print(c.get("cwd") or os.path.dirname(os.path.abspath(sys.argv[1])))' "$CFG" 2>/dev/null)
    [ -z "$LOG" ] && LOG=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("log",""))' "$CFG" 2>/dev/null)
    if [ -n "$EXE" ]; then
        case "$EXE" in /*) ;; *) EXE="$CWD/$EXE" ;; esac
        sec "engine binary"
        run ls -la "$EXE"
        run "$EXE" --version
    fi
else
    echo "no config given (arg 1)"
fi

sec "engine log (start lines and timing lines)"
if [ -n "$LOG" ] && [ -f "$LOG" ]; then
    run ls -la "$LOG"
    # the last start of the engine, filtered to what matters for decode speed
    grep -n -E 'layer split|pipeline-windows|SPLIT_OVERLAP|P2P|drafter|MTP|mtp|batch_groups|batch-groups|batch-mtp|expert cache|caches hold|FEWER CARDS|short of GPU memory|lend sizing|decode timing|GPU stages|ple|PLE|ngram|n-gram|kv|KV|VRAM|WARNING|error' "$LOG" | tail -n 300
else
    echo "no engine log found (arg 2, or a \"log\" key in the config)"
fi

sec "server processes now (read-only)"
ps -eo pid,user,etime,rss,args | grep -E 'strata|server.py' | grep -v grep | cut -c1-400
echo
echo "done"
