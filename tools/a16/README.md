# A16 decode work: diagnosis and how to measure it

Target: Qwen4-35B-A3B GSQ-RCO IQ3_XXS, 4x NVIDIA A16 dies (sm_86, CUDA 12.1, driver 530.30.02), RHEL8, no root,
`parallel: 4`, MTP `--spec 3 --spec-min-p 0.5`, int8 KV, layer split `auto`. Baseline: 59 tok/s for one stream and
about 84 tok/s for four streams together.

**To run the measurement, follow [REQUEST.md](REQUEST.md)** (`run_all.sh` runs every stage and packs the results).
The sections below are the first diagnosis and the harness's manual use.

## What the numbers say (static analysis, not yet measured on the box)

1. **The cards take turns. They are not each under-used.** The layer split is a pipeline: card 0 runs layers 0..a, then
   card 1, then card 2, then card 3 (the "Main" card: output head, MTP draft chain, verify). By default each verify window
   runs the stages **one after another** (`docs/MULTI_GPU.md`, "How the split works"). The sampled utilizations
   20 + 20 + 20 + 40 add up to about 100%. That means one card is busy at any moment. Faster kernels would shorten each
   card's turn but would not make the cards work at the same time.
2. **GPU 3 is the Main card.** It runs its share of the layers, plus the head, plus the 3-step MTP chain. That is why it
   shows about twice the utilization of the others.
3. **The overlap code exists but is off on this box.**
   - `--pipeline-windows 2` lets the first cards start the next window while the last card verifies. Its automatic
     default is HIP-only: on CUDA it is hard off (`program/generate.cpp`, the `pw_auto` block).
   - `parallel: 4` becomes `--batch 4`, and `--batch` turns pipeline windows off unless `STRATA_PW_WITH_BATCH=1` is set.
   - The draft layer moves to the first card (taking the MTP chain off GPU 3) only with `STRATA_MTP_STAGE0=1` on CUDA.
   - `STRATA_SPLIT_OVERLAP=1` (no host sync between stages) and `STRATA_P2P_HANDOFF=1` (hand-off in the next card's VRAM)
     are opt-in. The four A16 dies sit behind one PCIe switch (PIX), so P2P is likely to be available.
4. **Four streams:** on a 4-stage split, `--batch 4` defaults to 4 pipelined groups of one slot, and that path runs **no
   per-slot MTP drafts** (`docs/BATCHING.md`). About 21 tok/s per stream fits that. The alternatives are
   `--batch-groups 1 --batch-mtp` (serial windows, with drafts) or 2 groups.
5. A request with repetition penalties (`penalty_last_n`) decodes serially even with pipeline windows (said once in the
   log). Check whether the clients send them.

So the first levers are the existing switches, not new kernels. Each one must show a gain on this box before it becomes a
default. `STRATA_DECODE_TIMING=1` prints where each window's milliseconds go, per stage. Those lines decide what code to
write next.

## Step 1: facts (read-only, about a minute)

```sh
bash tools/a16/collect.sh /path/to/strata-qwen4.json [/path/to/engine.log] > a16-facts.txt 2>&1
```

## Step 2 (your box): container mode

The server runs in podman (`strata-latest-qwen4`), and the cards have no VRAM to spare for a second copy. So the harness
writes each arm's config over the file the container reads, runs `podman restart`, and measures on the server's own port.
At the end, and also after Ctrl-C, SIGTERM or an error, it puts the original config back and restarts. A copy of the
original is kept in `<out>/original-config.json`. Only a `kill -9` of the harness skips the restore: then copy that file back
by hand. **Production is down while it runs.**

```sh
D=/path/to/Strata-data        # the host folder that the container mounts as /data
nohup python3 tools/a16/a16_ab.py --config $D/qwen4-35b-a3b-a16.json --container strata-latest-qwen4 \
    --map /data=$D --out $D/a16-ab --load-timeout 2400 \
    --arms base,pw2_mtp0,pw2_mtp0_p2p,pw2_mtp0_split,overlap_p2p,bg1_bmtp,split_head --rounds 2 > a16-ab.out 2>&1 &
```

## Building the engine on the box, and using it

`build_engine.sh` builds the CUDA engine for sm_86 and CUDA 12.1 with the options of every engine of rounds 8 to 14.
It needs no network. It needs an image with the CUDA 12.1 toolkit and g++; cmake (3.24 or newer) and ninja can come
from a `buildtools` folder beside the source.

```sh
IMAGE=localhost/strata:a16-cuda12 LABEL=a16.1 sh tools/a16/build_engine.sh /path/to/work
```

It writes `/path/to/work/engine-<engine version>-a16.1` and changes no config. Move that folder into the data folder
and name it to `split_on.py`, which writes round 14's fastest setting into the live config and keeps the old one:

```sh
ENGINE=engine-0.1.79-a16.1 python3 tools/a16/split_on.py        # shows the change; add "on" to write it, "off" to go back
```

A fresh build is not the program that a round measured. Check its start lines (`split_on.py on` prints which) and
run a round against it before you rely on its speed.

## Step 2 (a box without containers): the A/B run

It starts its own server on port 18095, so **stop the production server first**: both cannot hold the VRAM at once.

```sh
python3 tools/a16/a16_ab.py --list                     # the arms and what each sets
python3 tools/a16/a16_ab.py --config /path/to/strata-qwen4.json \
    --python /path/to/the/python/that/runs/server.py \
    --out a16-ab --rounds 3
```

- Python 3.6 (RHEL8's `python3`) runs the harness. `--python` must be the 3.10+ interpreter that runs `server.py` today.
- The default arms are `base`, `pw2`, `pw2_mtp0`, `pw2_mtp0_p2p`, `overlap`, `p2p` and `cards3`. Add `bg1_bmtp`, `bg2`,
  `speccost` and `cards2` with `--arms ...` or `--arms all`.
- Each start loads the model (minutes), so 7 arms x 3 rounds takes a few hours. For a first look:
  `--arms base,pw2_mtp0 --rounds 1`.
- Results: `a16-ab/summary.md` and `a16-ab/results.jsonl`, with the engine's timing lines per arm. Every arm's config and
  logs are in `a16-ab/` too. Nothing else is written.
- `text = base` counts the greedy answers that are byte-identical to the base arm's. Pipeline windows promise the serial
  loop's tokens "up to CPU rounding", so a mismatch is worth reading, not an automatic fail.
