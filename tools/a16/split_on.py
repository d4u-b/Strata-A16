#!/usr/bin/env python3
"""Turn the tensor split (output heads and the layers' large matrices) on in the live config, or go back.

  python3 split_on.py          show what would change, change nothing
  python3 split_on.py on       save the config beside itself, then change it
  python3 split_on.py off      put the saved config back

Restart the container afterwards: podman restart strata-latest-qwen4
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
SAVED = CFG + ".before-split"
NAME = "engine-0.1.78-a16-ds"
ENV = {"STRATA_HEAD_SPLIT": "all", "STRATA_DENSE_SPLIT": "all", "STRATA_DENSE_SPLIT_BATCH": "0", "STRATA_PIPED_MTP": "2"}


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "show"
    if what not in ("show", "on", "off"):
        sys.exit(__doc__)
    if what == "off":
        if not os.path.exists(SAVED):
            sys.exit("nothing to go back to: %s does not exist" % SAVED)
        shutil.copy2(SAVED, CFG)
        os.remove(SAVED)
        print("the old config is back. Now: podman restart strata-latest-qwen4")
        return
    if not os.path.exists(os.path.join(D, NAME, "strata")):
        sys.exit("the new engine is not at %s: round 9 unpacks it there" % os.path.join(D, NAME))
    with open(CFG) as f:
        cfg = json.load(f)
    old = json.loads(json.dumps(cfg))
    cfg["exe"] = "/data/%s/strata" % NAME
    cfg["lib_dirs"] = ["/data/" + NAME]
    cfg["layer_split"] = "12,24,36"
    env = cfg["env"] = dict(cfg.get("env") or {})
    env.update(ENV)
    env.pop("STRATA_VHEAD_BITPLANE", None)   # breaks answers with a temperature
    args = cfg["args"] = list(cfg.get("args") or [])
    if "--batch-mtp" not in args:
        args.append("--batch-mtp")
    changed = [k for k in cfg if cfg[k] != old.get(k)]
    for k in changed:
        print("%s\n  now: %s\n  new: %s" % (k, json.dumps(old.get(k)), json.dumps(cfg[k])))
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
    print("\nwritten; the old one is %s\nNow: podman restart strata-latest-qwen4" % SAVED)


main()
