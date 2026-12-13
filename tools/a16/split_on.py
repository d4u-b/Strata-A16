#!/usr/bin/env python3
"""Make round 14's fastest setting (`m_fast`) the live config, or go back.

It keeps the live config and changes only this: the engine (engine-0.1.79-a16-moe), layers 12 / 12 / 12 / 4, drafts for several
requests, and the switches that `m_fast` ran with: output heads, the layers' large matrices and the routed experts on all cards
(the last two only while one request runs), the commits at the same time, split attention, lookup drafts and split top-k.

  python3 split_on.py          show what would change, change nothing
  python3 split_on.py on       save the config beside itself, then change it
  python3 split_on.py off      put the saved config back

Restart the container afterwards: podman restart strata-latest-qwen4
ENGINE=engine-... takes another engine folder of the data folder than round 14's (one that build_engine.sh made).
D and CFG can be set as for run_all.sh: D is the host folder that the container mounts as /data, from the environment
or from a line D=... in site.env beside this script.  Python 3.6 or newer, standard library only.
"""
import json
import os
import shutil
import sys


def data_dir():
    d = os.environ.get("D", "")
    env = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site.env")
    if not d and os.path.exists(env):
        with open(env) as f:
            for line in f:
                line = line.strip()
                if line.startswith("D="):
                    d = line[2:].strip().strip("'\"")
    if not d:
        sys.exit("D is not set: the host folder that the container mounts as /data. Set D=..., or write D=... into " + env)
    return d


D = data_dir()
CFG = os.environ.get("CFG", os.path.join(D, "qwen4-35b-a3b-a16.json"))
SAVED = CFG + ".before-round14"
NAME = os.environ.get("ENGINE") or "engine-0.1.79-a16-moe"     # a folder of the data folder; ENGINE names another one
# what `m_fast` set in round 14 (tools/a16/a16_ab.py, moe_arm): the live config ran with exactly these
ENV = {"STRATA_PIPED_MTP": "2", "STRATA_HEAD_SPLIT": "all", "STRATA_DENSE_SPLIT": "all", "STRATA_DENSE_SPLIT_BATCH": "0",
       "STRATA_QSA_SPLIT_ATTN": "1", "STRATA_PIPED_LOOKUP": "1", "STRATA_TOPK_SPLIT": "1", "STRATA_GU_NT512": "0",
       "STRATA_MOE_SPLIT": "1", "STRATA_MOE_SPLIT_BATCH": "0", "STRATA_COMMIT_OVERLAP": "1"}
# not set there: the bit-plane head breaks answers with a temperature, and 2 spare results (the default) beat 5
DROP = ("STRATA_VHEAD_BITPLANE", "STRATA_MOE_SPLIT_SPARE")
RESTART = "podman restart strata-latest-qwen4"
LOOK = ("After the restart the engine log must have four lines like\n"
        "  strata: STRATA_MOE_SPLIT: layers 12-23 (CUDA1): the experts of 12 layers on 4 cards, rows identical, ...\n"
        "A line with \"keep their experts on one card\" gives the reason why a group of layers was left as it was.")


def show(key, old, new):
    if key == "env":
        old, new = old or {}, new or {}
        for k in sorted(set(old) | set(new)):
            if old.get(k) != new.get(k):
                print("env %s\n  now: %s\n  new: %s" % (k, json.dumps(old.get(k)) if k in old else "(not set)",
                                                       json.dumps(new.get(k)) if k in new else "(taken out)"))
    else:
        print("%s\n  now: %s\n  new: %s" % (key, json.dumps(old), json.dumps(new)))


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "show"
    if what not in ("show", "on", "off"):
        sys.exit(__doc__)
    if what == "off":
        if not os.path.exists(SAVED):
            sys.exit("nothing to go back to: %s does not exist" % SAVED)
        shutil.copy2(SAVED, CFG)
        os.remove(SAVED)
        print("the old config is back. Now: " + RESTART)
        return
    if not os.path.exists(os.path.join(D, NAME, "strata")):
        sys.exit("there is no engine at %s (round 14's run_all.sh unpacks its own there; ENGINE names another folder)"
                 % os.path.join(D, NAME))
    with open(CFG) as f:
        cfg = json.load(f)
    old = json.loads(json.dumps(cfg))
    cfg["exe"] = "/data/%s/strata" % NAME
    cfg["lib_dirs"] = ["/data/" + NAME]
    cfg["layer_split"] = "12,24,36"
    env = cfg["env"] = dict(cfg.get("env") or {})
    env.update(ENV)
    for k in DROP:
        env.pop(k, None)
    args = cfg["args"] = list(cfg.get("args") or [])
    if "--batch-mtp" not in args:
        args.append("--batch-mtp")
    changed = [k for k in cfg if cfg[k] != old.get(k)]
    for k in changed:
        show(k, old.get(k), cfg[k])
    if not changed:
        print("nothing to change: the config has all of it already")
        return
    if what == "show":
        print("\nnothing written. To do it: python3 %s on" % sys.argv[0])
        return
    if not os.path.exists(SAVED):
        shutil.copy2(CFG, SAVED)
    with open(CFG + ".part", "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    shutil.copymode(CFG, CFG + ".part")
    os.replace(CFG + ".part", CFG)
    print("\nwritten; the old one is %s\nNow: %s\n\n%s\nTo go back: python3 %s off" % (SAVED, RESTART, LOOK, sys.argv[0]))


main()
