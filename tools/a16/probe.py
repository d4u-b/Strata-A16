#!/usr/bin/env python3
"""Read the running server's request history (GET /metrics) and summarize real decode speed.  Python 3.6+, stdlib.

    python3 tools/a16/probe.py --port 8087 --out a16-history.json
    python3 tools/a16/probe.py --port 8087 --live 3      # also send 3 short greedy requests, sampling nvidia-smi

Without --live it only reads: nothing is sent to the model.  --live adds a little load; run it when the server is idle.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request


def call(base, path, key, body=None, timeout=60):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    r = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None, headers=h)
    resp = urllib.request.urlopen(r, timeout=timeout)
    try:
        return json.loads(resp.read().decode("utf-8", "replace"))
    finally:
        resp.close()


def median(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def summarize(reqs):
    rows = []
    for r in reqs:
        t0, dur = r.get("time"), r.get("duration_s")
        if t0 is None or dur is None or not r.get("decode_tok_s"):
            continue
        rows.append(dict(r, _t1=t0 + dur))
    # a request is "concurrent" if any other request's interval overlaps it
    for r in rows:
        r["_conc"] = any(o is not r and o["time"] < r["_t1"] and r["time"] < o["_t1"] for o in rows)
    buckets = [(0, 8192, "<8K"), (8192, 32768, "8K-32K"), (32768, 131072, "32K-128K"), (131072, 10 ** 9, ">=128K")]
    out = ["| context (prompt_total) | mode | requests | median decode tok/s | p10-p90 | median output tokens | draft accept |",
           "|---|---|---|---|---|---|---|"]
    for lo, hi, name in buckets:
        for conc in (False, True):
            sel = [r for r in rows if lo <= (r.get("prompt_total") or 0) < hi and r["_conc"] == conc]
            if not sel:
                continue
            v = sorted(r["decode_tok_s"] for r in sel)
            off = sum(r.get("drafts_offered") or 0 for r in sel)
            acc = sum(r.get("drafts_accepted") or 0 for r in sel)
            out.append("| %s | %s | %d | %.1f | %.1f-%.1f | %s | %s |" % (
                name, "concurrent" if conc else "alone", len(sel), median(v), v[len(v) // 10], v[(9 * len(v)) // 10],
                median([r.get("output_tokens") for r in sel]), "%.0f%%" % (100.0 * acc / off) if off else "-"))
    return "\n".join(out)


def live(base, key, n):
    model = call(base, "/v1/models", key)["data"][0]["id"]
    samples = []
    try:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits",
                              "-lms", "100"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
    except OSError:
        p = None
    if p is not None:
        def rd():
            for line in p.stdout:
                a = [x.strip() for x in line.split(",")]
                if len(a) == 2:
                    try:
                        samples.append((time.time(), int(a[0]), float(a[1])))
                    except ValueError:
                        pass
        th = threading.Thread(target=rd)
        th.daemon = True
        th.start()
    res = []
    prompts = ["Write a Python function that merges overlapping intervals, with tests.",
               "Write about 300 words on how lighthouses were kept running before electricity.",
               "Explain TCP congestion control (slow start, AIMD, fast retransmit) in short paragraphs."]
    for i in range(n):
        body = {"model": model, "messages": [{"role": "user", "content": prompts[i % 3]}], "max_tokens": 300,
                "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time()
        d = call(base, "/v1/chat/completions", key, body, timeout=900)
        t1 = time.time()
        tm = d.get("timings") or {}
        util = {}
        for t, g, u in samples:
            if t0 + 0.3 <= t <= t1:          # skip the prompt's first moments
                util.setdefault(g, []).append(u)
        res.append({"tok_s": tm.get("predicted_per_second"), "tokens": d.get("usage", {}).get("completion_tokens"),
                    "util_mean": dict((str(g), round(sum(v) / len(v), 1)) for g, v in sorted(util.items()))})
        print("live %d: %s tok/s, util %s" % (i, tm.get("predicted_per_second"), res[-1]["util_mean"]), flush=True)
    if p is not None:
        p.terminate()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8087)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""))
    ap.add_argument("--out", default="a16-history.json")
    ap.add_argument("--live", type=int, default=0, help="send this many short greedy requests (adds load)")
    a = ap.parse_args()
    base = "http://%s:%d" % (a.host, a.port)
    m = call(base, "/metrics", a.api_key)
    reqs = m.get("requests") or []
    keep = ("time", "duration_s", "finish", "prompt_tokens", "reused", "output_tokens", "prompt_total", "prompt_read",
            "prompt_ms", "decode_ms", "decode_tok_s", "drafts_offered", "drafts_accepted", "hit_rate", "pcie_share",
            "first_engine_token_s", "engine_generated")
    slim = [dict((k, r.get(k)) for k in keep) for r in reqs]     # no prompt or answer text leaves the box
    eng = dict((k, v) for k, v in m.items() if k not in ("requests", "slots"))
    with open(a.out, "w") as fh:
        json.dump({"requests": slim, "metrics_other": eng}, fh, indent=1, default=str)
    print("history: %d requests -> %s" % (len(slim), a.out))
    print(summarize(slim))
    if a.live:
        r = live(base, a.api_key, a.live)
        with open(a.out, "r") as fh:
            d = json.load(fh)
        d["live"] = r
        with open(a.out, "w") as fh:
            json.dump(d, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
