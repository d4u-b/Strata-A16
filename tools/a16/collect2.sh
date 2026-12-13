#!/usr/bin/env bash
# Second round of read-only facts (host side, no root).  Changes nothing.
#
#   bash tools/a16/collect2.sh > a16-facts2.txt 2>&1
#
# Then, separately (reads the server's request history; add --live 3 when the server is idle):
#   python3 tools/a16/probe.py --port 8087 --out a16-history.json   >> a16-facts2.txt 2>&1
set -u
sec() { printf '\n===== %s =====\n' "$1"; }

sec "memory limits and swap"
echo "memlock soft: $(ulimit -Sl)  hard: $(ulimit -Hl)"
grep -E 'SwapTotal|SwapFree|MemAvailable|HugePages_Total|AnonHugePages' /proc/meminfo
PID=$(pgrep -u "$(id -u)" -f 'strata --serve' | head -1)
echo "engine pid: ${PID:-none}"
if [ -n "$PID" ]; then
    grep -E 'VmRSS|VmSwap|RssAnon|RssFile|Threads|Cpus_allowed_list|Mems_allowed_list' "/proc/$PID/status"
    echo "--- NUMA placement of the engine's memory (numa_maps totals, MiB per node)"
    awk '{for(i=1;i<=NF;i++) if($i ~ /^N[0-9]+=/){split($i,a,"=");n[a[1]]+=a[2]}} END{for(k in n) printf "%s %.0f MiB\n", k, n[k]*4/1024}' "/proc/$PID/numa_maps" 2>/dev/null
    echo "--- the engine's CPU affinity"
    taskset -pc "$PID" 2>&1
fi

sec "container"
command -v podman >/dev/null || echo "no podman on PATH"
podman ps --format '{{.ID}} {{.Image}} {{.Names}} {{.Status}}' 2>&1
for c in $(podman ps -q 2>/dev/null); do
    echo "--- $c"
    podman inspect "$c" --format 'image={{.ImageName}}
cmd={{json .Config.Cmd}}
entrypoint={{json .Config.Entrypoint}}
mounts={{range .Mounts}}{{.Source}}:{{.Destination}}:{{if .RW}}rw{{else}}ro{{end}} {{end}}
devices={{json .HostConfig.Devices}}
ulimits={{json .HostConfig.Ulimits}}
shm={{.HostConfig.ShmSize}} ipc={{.HostConfig.IpcMode}} network={{.HostConfig.NetworkMode}}
cpuset={{.HostConfig.CpusetCpus}} memory={{.HostConfig.Memory}}
annotations={{json .Config.Annotations}}' 2>&1 | sed -E 's/((KEY|TOKEN|PASSWORD|SECRET)[A-Z_]*=)[^ ",]*/\1***/Ig'
    echo "--- env (keys/tokens masked)"
    podman inspect "$c" --format '{{range .Config.Env}}{{println .}}{{end}}' 2>&1 | grep -E '^(CUDA|NVIDIA|STRATA|LD_|PATH)' | sed -E 's/((KEY|TOKEN|PASSWORD|SECRET)[A-Z_]*=).*/\1***/I'
    echo "--- inside: python, nvidia-smi, memlock"
    podman exec "$c" sh -c 'command -v nvidia-smi; ulimit -Sl; ulimit -Hl; ls /host/engines/terminal-latest/serve/server.py /host/engines/terminal-latest/python/bin/python3* 2>&1' 2>&1
done

sec "server log: recent request lines"
for f in /data/server.log; do [ -f "$f" ] && grep -E '\[strata\] done:' "$f" | tail -n 60; done
echo "(if /data is only inside the container, this section is empty: the probe below covers it)"
echo
echo "done"
