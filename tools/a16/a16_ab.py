#!/usr/bin/env python3
"""A/B harness for a layer split on 4x NVIDIA A16 (or any multi-GPU box).  Offline, no root, stdlib only.

Runs Python 3.6+ (RHEL8's system python3 is enough for this script).  The server itself is started with --python,
which must be the interpreter that already runs terminal/serve/server.py on the box (3.10 or newer).

For each arm it writes a variant of your run config into --out, starts the server on it, waits until the model is
loaded, then measures:
  * single stream: each prompt greedy (temperature 0, thinking off), decode tok/s from the server's own timings,
    MTP drafts offered/accepted from /metrics, a hash of the text (to compare with the base arm), and nvidia-smi
    utilization + memory sampled every 200 ms while the requests run;
  * N streams at once (--streams, default 4): aggregate tok/s = all completion tokens / wall time.
It then stops the server and keeps the engine's own lines from the engine log: "strata decode timing" (where a
window's time goes), "strata decode GPU stages" (per-stage GPU ms), and the lines that show whether a switch took
effect (pipeline windows, overlap, P2P, layer split, drafter card).

Arms run interleaved: round r runs every arm once, in an order rotated by r, so drift (heat, page cache) is spread.

    python3 tools/a16/a16_ab.py --config strata-qwen4.json --python /path/to/python3.11 \
        --out a16-ab-$(date +%F) --rounds 3

    python3 tools/a16/a16_ab.py ... --arms base,pw2_mtp0          # a subset
    python3 tools/a16/a16_ab.py ... --list                        # the arms and what each sets

Nothing outside --out is written.  The engine runs with STRATA_DECODE_TIMING=1 in every arm (one stderr line per request).
"""
import argparse
import re
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Each arm is applied on top of the base config.  args_add: engine flags appended (a flag already in the args is
# replaced with the arm's value).  env: merged into the config's "env".  gpu_keep: keep the first N cards of the base
# "gpu" list, and the split goes back to "auto".  server_args: extra flags for server.py.
ARMS = [
    {"name": "base", "why": "the box's config as it is (with --batch 4 on a 4-stage split: the serial loop for one stream)"},
    {"name": "pw2", "why": "pipeline windows: the first cards start the next window while the last card verifies",
     "args_add": ["--pipeline-windows", "2"], "env": {"STRATA_PW_WITH_BATCH": "1"}},
    {"name": "pw2_mtp0", "why": "pw2 + the draft layer on the FIRST card (takes the 3-step MTP chain off the head card)",
     "args_add": ["--pipeline-windows", "2"], "env": {"STRATA_PW_WITH_BATCH": "1", "STRATA_MTP_STAGE0": "1"}},
    {"name": "pw2_mtp0_p2p", "why": "pw2_mtp0 + hand-off buffers in the next card's VRAM over P2P (A16 dies share a switch)",
     "args_add": ["--pipeline-windows", "2"],
     "env": {"STRATA_PW_WITH_BATCH": "1", "STRATA_MTP_STAGE0": "1", "STRATA_P2P_HANDOFF": "1"}},
    {"name": "overlap", "why": "serial loop, but the next stage's graph launched early and waits on a GPU flag (no host sync)",
     "env": {"STRATA_SPLIT_OVERLAP": "1"}},
    {"name": "overlap_p2p", "why": "overlap + P2P hand-off", "env": {"STRATA_SPLIT_OVERLAP": "1", "STRATA_P2P_HANDOFF": "1"}},
    {"name": "p2p", "why": "serial loop, P2P hand-off only", "env": {"STRATA_P2P_HANDOFF": "1"}},
    {"name": "speccost", "why": "cost-aware MTP window (mixed on IQ3_XXS elsewhere; cheap to check)",
     "env": {"STRATA_SPEC_COST": "1"}},
    {"name": "cards3", "why": "three cards, auto split: one hand-off and one stage fewer per window", "gpu_keep": 3},
    {"name": "cards2", "why": "two cards, auto split (may not start if VRAM is short: recorded, not fatal)", "gpu_keep": 2},
    {"name": "bg1_bmtp", "why": "4 streams: one serial group with per-slot MTP drafts (default is 4 pipelined groups, no drafts)",
     "args_add": ["--batch-mtp", "--batch-groups", "1"]},
    {"name": "bg2", "why": "4 streams: two pipelined groups of two slots", "args_add": ["--batch-groups", "2"]},
    {"name": "split_head", "why": "layers 0-10 / 11-21 / 22-32 / 33-39: the head card (GPU 3) gets 7 layers, for the "
                                  "pipelined 4-stream groups, whose speed is the slowest card's", "layer_split": "11,22,33"},
    {"name": "pw2_mtp0_split", "why": "pw2_mtp0 with layers 0-9 / 10-20 / 21-31 / 32-39: the draft chain's card keeps 10, "
                                      "the head card gets 8", "layer_split": "10,21,32",
     "args_add": ["--pipeline-windows", "2"], "env": {"STRATA_PW_WITH_BATCH": "1", "STRATA_MTP_STAGE0": "1"}},
    {"name": "split_12", "why": "layers 12 / 12 / 12 / 4: the head card's head + draft work counted as ~8 layers",
     "layer_split": "12,24,36"},
    {"name": "split_13", "why": "layers 13 / 13 / 13 / 1: the head card keeps one layer (needs VRAM on cards 0-2)",
     "layer_split": "13,26,39"},
    {"name": "split_12_13", "why": "layers 12 / 13 / 13 / 2: between split_12 and split_13", "layer_split": "12,25,38"},
    {"name": "hc_last", "why": "the host thread on the last core of the card node (checks the CPU-pinning question)",
     "env": {"STRATA_HOST_CORE": "last"}},
    # MTP drafts inside the pipelined stream groups (BATCHING.md, STRATA_PIPED_MTP): the drafts run on the head card,
    # so the best split moves with them, hence the grid
    {"name": "piped1", "why": "4 streams: each pipelined group carries 1 MTP proposal per slot (auto split)",
     "args_add": ["--batch-mtp"], "env": {"STRATA_PIPED_MTP": "1"}},
    {"name": "piped1_s11", "why": "piped1 with layers 11 / 11 / 11 / 7", "layer_split": "11,22,33",
     "args_add": ["--batch-mtp"], "env": {"STRATA_PIPED_MTP": "1"}},
    {"name": "piped1_s12", "why": "piped1 with layers 12 / 12 / 12 / 4", "layer_split": "12,24,36",
     "args_add": ["--batch-mtp"], "env": {"STRATA_PIPED_MTP": "1"}},
    {"name": "piped1_s13", "why": "piped1 with layers 13 / 13 / 13 / 1", "layer_split": "13,26,39",
     "args_add": ["--batch-mtp"], "env": {"STRATA_PIPED_MTP": "1"}},
    # on top of the best arm of an earlier stage (--best-from)
    {"name": "best", "why": "the best arm of --best-from, measured again", "on_best": True},
    {"name": "best_p2p", "why": "best + hand-off buffers in the next card's VRAM over P2P", "on_best": True,
     "env": {"STRATA_P2P_HANDOFF": "1"}},
    {"name": "best_piped2", "why": "best + up to 2 MTP proposals per slot in the pipelined groups", "on_best": True,
     "args_add": ["--batch-mtp"], "env": {"STRATA_PIPED_MTP": "2"}},
    {"name": "best_par8", "why": "best with 8 batch slots (4 groups of 2), measured at 4 and 8 streams", "on_best": True,
     "cfg": {"parallel": 8}, "streams": [4, 8]},
    # one stream: the draft window
    {"name": "spec2", "why": "one stream: --spec 2 (one proposal per window)", "args_add": ["--spec", "2"]},
    {"name": "spec4", "why": "one stream: --spec 4 (up to 3 proposals per window)", "args_add": ["--spec", "4"]},
    {"name": "spec4_p03", "why": "one stream: --spec 4 --spec-min-p 0.3 (longer windows)",
     "args_add": ["--spec", "4", "--spec-min-p", "0.3"]},
    {"name": "minp07", "why": "one stream: --spec-min-p 0.7 (shorter windows, fewer rejected rows)",
     "args_add": ["--spec-min-p", "0.7"]},
    # where the time goes: the engine's own GPU stamps.  The stamps turn some fused kernels off, so the speed of these
    # arms is not comparable; only the shares of the time are read from them
    {"name": "prof", "why": "profile (auto split): GPU time per kernel group, per card, and of the MTP draft chain",
     "env": {"STRATA_VERIFY_PROFILE": "1", "STRATA_MTP_PROFILE": "1", "STRATA_DRAFT_TIMING": "1", "STRATA_SPLIT_TIMING": "1"}},
    {"name": "prof_best", "why": "the same profile on the best arm of --best-from", "on_best": True,
     "env": {"STRATA_VERIFY_PROFILE": "1", "STRATA_MTP_PROFILE": "1", "STRATA_DRAFT_TIMING": "1", "STRATA_SPLIT_TIMING": "1"}},
]
# Round 5: the engine's own off-by-default switches, one at a time, on the split round 4 picked (12,24,36).
# (name, env, group, why).  Of a group only the best one goes into the stack: they replace the same kernel.
SCREEN = [
    ("bitplane", {"STRATA_VHEAD_BITPLANE": "1"}, "head", "output head: exact two-stage argmax, reads 286 instead of 398 MiB"),
    ("q6packed", {"STRATA_Q6_PACKED": "1"}, "head", "output head: Q6_K repacked"),
    ("fuse_head_gr", {"STRATA_FUSE_HEAD_GR": "1"}, None, "the last mixer read fused before the head and in the draft layer"),
    ("expdec", {"STRATA_EXPDEC": "1"}, None, "experts: gate/up with the activations in shared memory"),
    ("iq_tables", {"STRATA_IQ_STAGE_TABLES": "1"}, None, "experts: the IQ3 codebook staged in shared memory"),
    ("expmode0", {"STRATA_EXP_MODE": "0"}, None, "experts: without the fused step (tuned on cards with 28+ SMs; this one has 10)"),
    ("fuse_decode", {"STRATA_FUSE_DECODE": "1"}, None, "the decode matvec / expert fusions of the Pascal set"),
    ("dense_tc0", {"STRATA_DENSE_I8_TC": "0"}, "dense", "dense matrices without the tensor-core kernels"),
    ("q8_inplace", {"STRATA_Q8_INPLACE": "1"}, "dense", "dense Q8_0 repacked in place (rounds differently)"),
    ("q8_packed", {"STRATA_Q8_PACKED": "1"}, "dense", "dense Q8_0 from a packed copy"),
    ("il0", {"STRATA_MMVQ_IL": "0"}, None, "dense matrices without the interleaved 2-4 token kernels"),
    ("qdedup", {"STRATA_VERIFY_QDEDUP": "1"}, None, "no second quantization of the same activations"),
    ("hc_q8", {"STRATA_HC_Q8": "1"}, "hc", "hyper-connection weights read as 8-bit (rounds differently)"),
    ("gr_norm_fast", {"STRATA_GR_NORM_FAST": "1"}, None, "hyper-connection norm, register split"),
    ("gr_down_tg", {"STRATA_GR_DOWN_TG": "1"}, None, "hyper-connection down projection, token groups"),
    ("tsum", {"STRATA_TSUM": "1"}, None, "sums as one butterfly per warp"),
    ("side0", {"STRATA_SIDE_MIXER": "0"}, None, "no parallel graph branches (tuned on cards with 28+ SMs)"),
    ("split_attn", {"STRATA_QSA_SPLIT_ATTN": "1"}, None, "decode attention split over more blocks"),
    ("nv8211", {"STRATA_NV8211": "1"}, None, "the community NVIDIA set (PR #8211)"),
    ("p2p", {"STRATA_P2P_HANDOFF": "1"}, None, "hand-off card to card"),
    ("self_commit", {"STRATA_BATCH_SELF_COMMIT": "1"}, None, "4 streams: no separate commit graph"),
    ("launch_first", {"STRATA_PIPED_LAUNCH_FIRST": "1"}, None, "4 streams: start the next window before the bookkeeping"),
]
for _n, _e, _g, _w in SCREEN:
    ARMS.append({"name": "s_" + _n, "why": _w, "layer_split": "12,24,36", "env": _e, "group": _g, "screen": True})
P4 = {"STRATA_P4_TIMING": "1"}
PROF = {"STRATA_VERIFY_PROFILE": "1", "STRATA_MTP_PROFILE": "1", "STRATA_DRAFT_TIMING": "1", "STRATA_SPLIT_TIMING": "1"}
ARMS += [
    {"name": "s12", "why": "the reference of the screen: layers 12 / 12 / 12 / 4, nothing else", "layer_split": "12,24,36"},
    {"name": "s12_p4", "why": "s12 + the engine's pipeline timer (where the cards wait with 4 streams)",
     "layer_split": "12,24,36", "env": P4},
    {"name": "stack", "why": "every screened switch that was faster and kept the text, together", "on_stack": "exact"},
    {"name": "stack_any", "why": "the same, also switches that changed the text", "on_stack": "any"},
    {"name": "stack_par8", "why": "stack with 8 slots, at 4 and 8 streams", "on_stack": "exact", "cfg": {"parallel": 8},
     "streams": [4, 8]},
    {"name": "s12_par8", "why": "s12 with 8 slots, at 4 and 8 streams", "layer_split": "12,24,36", "cfg": {"parallel": 8},
     "streams": [4, 8]},
    {"name": "s12_par8_slots", "why": "s12_par8 with one attention launch for the slots of a group", "layer_split": "12,24,36",
     "cfg": {"parallel": 8}, "streams": [4, 8], "env": {"STRATA_QSA_SLOTS": "1"}},
    {"name": "stack_prof", "why": "stack with the kernel profile and the pipeline timer", "on_stack": "exact",
     "env": dict(PROF, **P4)},
]
# Round 6: long conversations, as in the box's own /metrics history (118K tokens of context on average, 97% of it
# reused, one request at a time or two).  All on the bit-plane head, the one switch of round 5 that made windows faster.
BP = {"STRATA_VHEAD_BITPLANE": "1"}
S11 = "11,22,33"          # with the bit-plane head the head card has room for three more layers
PM = ["--batch-mtp"]
PM1 = dict(BP, STRATA_PIPED_MTP="1")
DF2_PACK = "dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
REAL = [
    {"name": "r_bp", "why": "the bit-plane output head", "layer_split": "12,24,36", "env": BP},
    {"name": "r_bp11", "why": "r_bp with layers 11 / 11 / 11 / 7 (the arms below are built on this one)",
     "layer_split": S11, "env": BP},
    {"name": "r_pm1", "why": "several requests: 1 draft per slot", "layer_split": S11, "env": PM1, "args_add": PM},
    {"name": "r_pm2", "why": "several requests: up to 2 drafts per slot", "layer_split": S11, "args_add": PM,
     "env": dict(BP, STRATA_PIPED_MTP="2")},
    {"name": "r_sr", "why": "r_pm1 + a follow-up is read in the slot that holds the conversation (no K/V copy)",
     "layer_split": S11, "args_add": PM, "env": dict(PM1, STRATA_SLOT_READ="1", STRATA_SLOT_READ_WIDE="1")},
    {"name": "r_sra", "why": "r_sr + the next piece of the follow-up goes through an idle group", "layer_split": S11,
     "args_add": PM, "env": dict(PM1, STRATA_SLOT_READ="1", STRATA_SLOT_READ_WIDE="1", STRATA_SLOT_READ_AHEAD="1")},
    {"name": "r_conc", "why": "a prompt is read beside the running answers instead of stopping them", "layer_split": S11,
     "env": dict(BP, STRATA_PIPED_CONCURRENT="1")},
    {"name": "r_spec4", "why": "one request: up to 3 drafts per window", "layer_split": S11, "env": BP,
     "args_add": ["--spec", "4"]},
    {"name": "r_spec5", "why": "one request: up to 4 drafts, only while the draft layer is 60% sure", "layer_split": S11,
     "env": BP, "args_add": ["--spec", "5", "--spec-min-p", "0.6"]},
    {"name": "r_lk8", "why": "one request: drafts copied from the context, windows of up to 8", "layer_split": S11,
     "env": BP, "args_add": ["--lookup-max-t", "8"]},
    {"name": "r_chain2", "why": "one request: up to 2 drafts copied from the context after the draft layer's",
     "layer_split": S11, "env": BP, "args_add": ["--lookup-chain", "2"]},
    {"name": "r_df2", "why": "one request: the DFlash2 draft model instead of MTP", "layer_split": S11, "env": BP,
     "cfg": {"drafting": "dflash2", "dflash2": {"pack": "/data/" + DF2_PACK, "family": "qwen4", "tap": "block-input"}},
     "needs": "/data/" + DF2_PACK},
    {"name": "r_prof", "why": "r_bp11 with the kernel profile and the pipeline timer (its speed does not count)",
     "layer_split": S11, "env": dict(BP, **dict(PROF, **P4)), "rounds": 1},
]
ARMS += REAL
# Round 7: drafts that follow the load (STRATA_PIPED_MTP_LOAD, the patched 0.1.78), and where its neighbours stand.
# Every arm sets all its switches, so a live config that already has some of them does not leak in.
NEW = "/data/engine-0.1.78-a16"
def load_arm(name, why, split, drafts, load="", new=True):
    arm = {"name": name, "why": why, "layer_split": split,
           "env": dict(BP, STRATA_PIPED_MTP=str(drafts), STRATA_PIPED_MTP_LOAD=load)}
    arm["args_add" if drafts else "args_del"] = PM
    if new:
        arm["cfg"] = {"exe": NEW + "/strata", "lib_dirs": [NEW]}
        arm["needs"] = NEW + "/strata"
    return arm
S12 = "12,24,36"
LOAD = [
    load_arm("l_new", "base on the new engine: does 0.1.78 itself change anything?", S11, 2),
    load_arm("l_s12", "up to 2 drafts per slot, layers 12 / 12 / 12 / 4", S12, 2),
    load_arm("l_one", "1 draft per slot, layers 12 / 12 / 12 / 4", S12, 1),
    load_arm("l_none", "no drafts with several requests, layers 12 / 12 / 12 / 4", S12, 0),
    load_arm("l_load", "2 drafts for 1 or 2 slots, 1 for 3, none for 4; layers 12 / 12 / 12 / 4", S12, 2, "2,2,1,0"),
    load_arm("l_load1", "2 drafts for 1 or 2 slots, 1 for 3 and 4; layers 12 / 12 / 12 / 4", S12, 2, "2,2,1,1"),
    load_arm("l_load11", "l_load with layers 11 / 11 / 11 / 7", S11, 2, "2,2,1,0"),
]
ARMS += LOAD
# Round 8: the output heads computed on all four cards (STRATA_HEAD_SPLIT), with sampled requests (--sample).  The bit-plane head
# is off everywhere: it breaks sampled answers.  Every arm sets all its switches.
HS = "/data/engine-0.1.78-a16-hs"
def head_arm(name, why, split="", drafts=2, new=True):
    arm = {"name": name, "why": why, "layer_split": S12,
           "env": {"STRATA_VHEAD_BITPLANE": "0", "STRATA_PIPED_MTP": str(drafts), "STRATA_HEAD_SPLIT": split}}
    arm["args_add" if drafts else "args_del"] = PM
    if new:
        arm["cfg"] = {"exe": HS + "/strata", "lib_dirs": [HS]}
        arm["needs"] = HS + "/strata"
    return arm
HEAD = [
    head_arm("h_ref", "base on the new engine, nothing divided: the h_ arms compare with this one"),
    head_arm("h_main", "the main output head on 4 cards", "main"),
    head_arm("h_draft", "the draft layer's head on 4 cards", "draft"),
    head_arm("h_all", "both heads on 4 cards", "all"),
    head_arm("h_nodraft", "both heads on 4 cards, no drafts with several requests", "all", 0),
]
ARMS += HEAD
# Round 9: the layers' large matrices on all four cards as well (STRATA_DENSE_SPLIT), sampled requests.  Both heads are divided in
# every arm but base.
DS = "/data/engine-0.1.78-a16-ds"
def dense_arm(name, why, split="", env=None):
    arm = head_arm(name, why, "all")
    arm["env"].update({"STRATA_DENSE_SPLIT": split, "STRATA_DENSE_SPLIT_BATCH": ""})
    arm["env"].update(env or {})
    arm["cfg"] = {"exe": DS + "/strata", "lib_dirs": [DS]}
    arm["needs"] = DS + "/strata"
    return arm
DENSE = [
    dense_arm("d_ref", "round 8's winner on the new engine: the d_ arms compare with this one"),
    dense_arm("d_in", "the matrices that read each mixer's input on 4 cards", "in"),
    dense_arm("d_all", "the mixers' output matrices too", "all"),
    dense_arm("d_solo", "as d_all, but only while one request runs", "all", {"STRATA_DENSE_SPLIT_BATCH": "0"}),
    dict(dense_arm("d_prof", "d_all with the kernel profile and the pipeline timer (its speed does not count)", "all",
                   dict(PROF, STRATA_VERIFY_NODES="1", **P4)), rounds=1),
]
ARMS += DENSE
# Round 11: the routed experts on all four cards (STRATA_MOE_SPLIT) and the cards' commits at the same time
# (STRATA_COMMIT_OVERLAP), engine 0.1.79 with the server's kernel change.  Every arm sets every switch, so a live config that
# already has some of them does not leak in.
MX = "/data/engine-0.1.79-a16-moe"
def moe_arm(name, why, env=None, args=None):
    arm = {"name": name, "why": why, "layer_split": S12,
           "env": {"STRATA_VHEAD_BITPLANE": "0", "STRATA_PIPED_MTP": "2", "STRATA_HEAD_SPLIT": "all", "STRATA_DENSE_SPLIT": "all",
                   "STRATA_DENSE_SPLIT_BATCH": "0", "STRATA_QSA_SPLIT_ATTN": "0", "STRATA_PIPED_LOOKUP": "0",
                   "STRATA_TOPK_SPLIT": "0", "STRATA_GU_NT512": "0", "STRATA_MOE_SPLIT": "0", "STRATA_MOE_SPLIT_BATCH": "0",
                   "STRATA_MOE_SPLIT_SPARE": "", "STRATA_COMMIT_OVERLAP": "0"},
           "args_add": PM + (args or []), "cfg": {"exe": MX + "/strata", "lib_dirs": [MX]}, "needs": MX + "/strata"}
    arm["env"].update(env or {})
    return arm
MOE1 = {"STRATA_MOE_SPLIT": "1"}
MALL = dict(MOE1, STRATA_COMMIT_OVERLAP="1")
MOE = [
    moe_arm("m_ref", "heads and layer matrices on 4 cards, as round 10's o_solo, on the new engine: the m_ arms compare with this one"),
    moe_arm("m_moe", "the routed experts on 4 cards too", MOE1),
    moe_arm("m_moe5", "m_moe, each other card may return 5 results beyond an even share (default 2)",
            dict(MOE1, STRATA_MOE_SPLIT_SPARE="5")),
    moe_arm("m_commit", "m_ref, the four cards commit at the same time", {"STRATA_COMMIT_OVERLAP": "1"}),
    moe_arm("m_all", "experts on 4 cards and the commits at the same time", MALL),
    moe_arm("m_win", "m_all, the draft layer looks back 8192 tokens instead of 32768", MALL, ["--mtp-window", "8192"]),
    moe_arm("m_fast", "m_all with split attention, the lookup drafts for several requests and the split top-k "
                      "(split attention rounds differently: the text may differ)",
            dict(MALL, STRATA_QSA_SPLIT_ATTN="1", STRATA_PIPED_LOOKUP="1", STRATA_TOPK_SPLIT="1")),
    dict(moe_arm("m_prof", "m_all with the kernel profile and the pipeline timer (its speed does not count)",
                 dict(MALL, STRATA_VERIFY_NODES="1", **dict(PROF, **P4))), rounds=1),
]
ARMS += MOE
# The stages of the full run (run_all.sh): each is one harness call into its own folder
STAGES = {
    "split": "base,split_head,split_12,split_12_13,split_13,piped1,piped1_s11,piped1_s12,piped1_s13",
    "prof": "base,prof,prof_best",
    "best": "base,best,best_p2p,best_piped2,best_par8",
    "screen": "base,s12,s12_p4," + ",".join("s_" + x[0] for x in SCREEN),
    "stack": "base,s12,stack,stack_any,s12_par8,s12_par8_slots,stack_par8,stack_prof",
    "real": "base," + ",".join(x["name"] for x in REAL),
    "load": "base," + ",".join(x["name"] for x in LOAD),
    "head": "base," + ",".join(x["name"] for x in HEAD),
    "dense": "base," + ",".join(x["name"] for x in DENSE),
    "moe": "base," + ",".join(x["name"] for x in MOE),
    "solo": "base,spec2,spec4,spec4_p03,minp07,speccost,hc_last",
}
DEFAULT_ARMS = "base,pw2,pw2_mtp0,pw2_mtp0_p2p,overlap,p2p,cards3"

PROMPTS = [
    ("code", "Write a Python function that parses an ISO-8601 date string without using datetime, with docstring and "
             "five unit tests. Explain each branch briefly."),
    ("prose", "Write a calm, detailed story of about 400 words about a lighthouse keeper who repairs an old radio."),
    ("facts", "Explain how a CPU cache hierarchy works: L1, L2, L3, cache lines, associativity, write-back, and "
              "coherence across cores. Use short paragraphs."),
]

LOG_KEYS = ("SLOT_READ", "read the ", "on a thread of its own", "DFlash2", "dflash2", "lookup", "strata decode timing", "decode GPU stages", "mtp profile", "mtp draft timing", "strata serve: stage",
            "strata p4", "bit-plane", "speed switches", "WARNING", "batch_slots", "PIPED", "piped", "slot drafters", "pipeline-windows", "SPLIT_OVERLAP", "P2P", "layer split", "HEAD_SPLIT", "DENSE_SPLIT", "MOE_SPLIT", "COMMIT_OVERLAP", "of VRAM free", "window graph has",
            "drafter", "MTP", "batch_groups", "batch-groups", "--batch-mtp", "FEWER CARDS", "short of GPU memory",
            "expert cache", "out of memory", "error", "ERR ")


def log(msg):
    sys.stderr.write("[a16_ab %s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stderr.flush()


# ---------------------------------------------------------------- config variants
def set_flag(args, flag, values):
    """Replace flag (and its values, as many as given) in args, or append it."""
    out = list(args)
    if flag in out:
        i = out.index(flag)
        del out[i:i + 1 + len(values)]
        out[i:i] = [flag] + list(values)
    else:
        out += [flag] + list(values)
    return out


def apply_args(args, add):
    out = list(args)
    i = 0
    while i < len(add):
        flag = add[i]
        vals = []
        j = i + 1
        while j < len(add) and not str(add[j]).startswith("--"):
            vals.append(add[j])
            j += 1
        out = set_flag(out, flag, vals)
        i = j
    return out


def overlay(best, arm):
    """The arm on top of the best arm: args, env and cfg merged, the arm's own values win."""
    if not arm.get("on_best") or best is None:
        return arm
    out = dict(best)
    out["name"], out["why"] = arm["name"], arm["why"]
    out["args_add"] = list(best.get("args_add", [])) + list(arm.get("args_add", []))
    out["env"] = dict(best.get("env", {}), **arm.get("env", {}))
    out["cfg"] = dict(best.get("cfg", {}), **arm.get("cfg", {}))
    for k in ("layer_split", "gpu_keep", "streams"):
        if k in arm:
            out[k] = arm[k]
    out.pop("on_best", None)
    return out


def variant(base, arm, log_path):
    cfg = json.loads(json.dumps(base))
    for k, v in arm.get("cfg", {}).items():
        cfg[k] = v
    kept = [str(a) for a in (cfg.get("args") or []) if str(a) not in arm.get("args_del", [])]    # (flags without a value)
    cfg["args"] = apply_args(kept, arm.get("args_add", []))
    env = dict(cfg.get("env") or {})
    env.update(arm.get("env", {}))
    env["STRATA_DECODE_TIMING"] = "1"
    cfg["env"] = env
    if arm.get("gpu_keep"):
        gpus = cfg.get("gpu")
        if isinstance(gpus, str):
            gpus = [int(x) for x in gpus.split(",") if x.strip()]
        if not gpus:
            gpus = [0, 1, 2, 3]
        cfg["gpu"] = list(gpus)[:arm["gpu_keep"]]
        cfg["layer_split"] = "auto"
        cfg.pop("gpu_roles", None)          # roles name cards; the kept list decides here
    if arm.get("layer_split"):
        cfg["layer_split"] = arm["layer_split"]
    cfg["log"] = log_path
    return cfg


# ---------------------------------------------------------------- container mode: paths as the container sees them
def to_host(a, path):
    for c, h in a.maps:
        if path == c or path.startswith(c.rstrip("/") + "/"):
            return h.rstrip("/") + path[len(c.rstrip("/")):]
    return path


def to_container(a, path):
    for c, h in a.maps:
        if path == h or path.startswith(h.rstrip("/") + "/"):
            return c.rstrip("/") + path[len(h.rstrip("/")):]
    return None


def file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def copy_tail(src, offset, dst):
    try:
        with open(src, "rb") as f:
            f.seek(offset)
            data = f.read()
        with open(dst, "ab") as g:
            g.write(data)
    except (IOError, OSError):
        pass


# ---------------------------------------------------------------- HTTP
# --sample: what the requests ask for.  The seed is fixed, so the same logits give the same text.
SAMPLE = {"temperature": 0.7, "top_p": 0.9, "repetition_penalty": 1.05, "seed": 7}


def looping(text):
    """Whether an answer repeats itself without end ("TheTheThe"): a unit of 1 to 60 characters that holds a letter, 12 times
    or more in a row (and at least 36 characters in all)."""
    for m in re.finditer(r"(.{1,60}?)\1{11,}", text, re.S):
        if len(m.group(0)) >= 36 and any(ch.isalpha() for ch in m.group(1)):
            return True
    return False


class Api(object):
    def __init__(self, port, key):
        self.base = "http://127.0.0.1:%d" % port
        self.key = key

    def _req(self, path, body=None, timeout=60):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(self.base + path, data=data, headers=h)
        try:
            resp = urllib.request.urlopen(r, timeout=timeout)
        except urllib.error.HTTPError as e:         # the server's reason, not only the number
            raise RuntimeError("HTTP %d: %s" % (e.code, e.read().decode("utf-8", "replace")[:300]))
        try:
            return json.loads(resp.read().decode("utf-8", "replace"))
        finally:
            resp.close()

    def get(self, path, timeout=30):
        return self._req(path, None, timeout)

    def chat(self, model, content, max_tokens):
        msgs = content if isinstance(content, list) else [{"role": "user", "content": content}]
        body = {"model": model, "messages": msgs, "max_tokens": max_tokens,
                "temperature": 0, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        body.update(self.sample or {})
        t0 = time.time()
        d = self._req("/v1/chat/completions", body, timeout=1800)
        return d, time.time() - t0


# ---------------------------------------------------------------- nvidia-smi sampler (read-only, no root needed)
class GpuSampler(object):
    def __init__(self):
        self.samples = []      # (t, idx, util, mem_mib, sm_mhz, watts)
        self.proc = None
        self.th = None

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,clocks.sm,power.draw",
                 "--format=csv,noheader,nounits",
                 "-lms", "200"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
        except OSError:
            self.proc = None
            return
        self.th = threading.Thread(target=self._read)
        self.th.daemon = True
        self.th.start()

    def _read(self):
        for line in self.proc.stdout:
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 3:
                try:
                    extra = []
                    for x in p[3:5]:
                        try:
                            extra.append(float(x))
                        except ValueError:
                            extra.append(None)
                    extra += [None] * (2 - len(extra))
                    self.samples.append((time.time(), int(p[0]), float(p[1]), float(p[2]), extra[0], extra[1]))
                except ValueError:
                    pass

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except Exception:
                self.proc.kill()

    def window(self, t0, t1):
        per = {}
        for t, i, u, m, mhz, w in self.samples:
            if t0 <= t <= t1:
                per.setdefault(i, []).append((u, m, mhz, w))
        out = {}
        for i, v in sorted(per.items()):
            mh = [x[2] for x in v if x[2] is not None]
            ws = [x[3] for x in v if x[3] is not None]
            out[str(i)] = {"util_mean": round(sum(x[0] for x in v) / len(v), 1),
                           "util_max": max(x[0] for x in v), "mem_max_mib": max(x[1] for x in v), "n": len(v),
                           "sm_mhz_min": min(mh) if mh else None, "watts_max": max(ws) if ws else None}
        return out


# ---------------------------------------------------------------- one arm, one round
def start_server(a, cfg_path, arm, out_log):
    cmd = [a.python, a.server, "--engine", a.engine,
           "--config", cfg_path, "--port", str(a.port)] + arm.get("server_args", []) + a.server_arg
    log("start: " + " ".join(cmd))
    f = open(out_log, "ab")
    p = subprocess.Popen(cmd, cwd=os.path.dirname(os.path.dirname(a.server)), stdout=f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    return p, f


class ContainerProc(object):
    """podman restart, then poll() answers like a process: None while the container runs."""
    def __init__(self, a):
        self.name = a.container
        self.returncode = None
        r = subprocess.call(["podman", "restart", "-t", "60", self.name])
        if r != 0:
            self.returncode = r

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        try:
            out = subprocess.check_output(["podman", "inspect", "-f", "{{.State.Running}}", self.name],
                                          universal_newlines=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
        return None if out == "true" else 1


def restore_container(a):
    with open(a.live_config, "wb") as fh:
        fh.write(a.original_bytes)
    log("restored %s; podman restart %s" % (a.live_config, a.container))
    subprocess.call(["podman", "restart", "-t", "60", a.container])


def stop_server(p, f):
    try:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except OSError:
        pass
    try:
        p.wait(120)
    except Exception:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except OSError:
            pass
        p.wait(30)
    f.close()
    time.sleep(5)          # let the driver release the cards before the next arm starts


def wait_loaded(api, p, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            return "server exited with code %s" % p.returncode
        try:
            h = api.get("/health", timeout=10)
            if h.get("loaded"):
                return None
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(3)
    return "not loaded after %d s" % timeout


def metrics_last(api):
    try:
        reqs = api.get("/metrics").get("requests") or [{}]
        return reqs[0] if reqs else {}
    except Exception:
        return {}


def metrics_drafts(api, n):
    """Drafts offered / accepted summed over the n latest requests of /metrics (the n streams just run)."""
    try:
        reqs = (api.get("/metrics").get("requests") or [])[:n]
    except Exception:
        return {}
    return {"drafts_offered": sum(r.get("drafts_offered") or 0 for r in reqs),
            "drafts_accepted": sum(r.get("drafts_accepted") or 0 for r in reqs)}


# ---------------------------------------------------------------- long conversations (the 'real' stage)
LONG_FILES = {"A": ("argparse.py", "inspect.py", "subprocess.py", "tarfile.py", "doctest.py"),
              "B": ("datetime.py", "_pydatetime.py", "optparse.py", "zipfile.py", "pdb.py", "locale.py")}
LONG_CHARS = {"A": 360000, "B": 200000}
NOTE = ("2024-03-05 10:%02d:07 worker-%d INFO step %d done in %d ms, queue %d, retries %d\n")
LONG_TURNS = {
    "A": [("edit", "Rewrite the class HelpFormatter's method _split_lines and _fill_text from argparse.py with type hints and "
                   "docstrings. Keep the behaviour. Output the code only."),
          ("log", "Here is a log of our tool:\n%sExplain in detail which of the functions above you would instrument to find slow "
                  "steps, and why."),
          ("tests", "Write unit tests for FileType and Namespace from argparse.py.")],
    "A2": [("edit", "Show subprocess.py's function list2cmdline again, with type hints added. Output the code only."),
           ("log", "One more log:\n%sDescribe how you would restructure the process handling to make it easier to test.")],
    "B": [("log", "This is today's log:\n%sExplain how time zones are handled in the code above, step by step."),
          ("edit", "Rewrite the function _days_before_year and _ymd2ord from the datetime code with type hints and a "
                   "docstring each. Output the code only.")],
}


def long_text(which):
    """Source files of this Python's standard library: the same text for every arm, nothing private."""
    lib = os.path.dirname(os.__file__)
    out, left = [], LONG_CHARS[which]
    for n in LONG_FILES[which]:
        try:
            with open(os.path.join(lib, n), "rb") as fh:
                t = fh.read().decode("utf-8", "replace")[:left]
        except (IOError, OSError):
            continue
        out.append("### %s\n```python\n%s\n```\n" % (n, t))
        left -= len(t)
        if left <= 0:
            break
    return "".join(out)


def long_log(seed):
    return "".join(NOTE % ((seed + i) % 60, i % 4, seed * 100 + i, (i * 37 + seed) % 900, i % 7, i % 3) for i in range(16))


def long_turn(api, model, msgs, text, max_tokens):
    """One turn of a conversation; the answer joins msgs.  Returns the turn's numbers (no text)."""
    msgs.append({"role": "user", "content": text})
    t0 = time.time()
    d, wall = api.chat(model, msgs, max_tokens)
    c = d["choices"][0]["message"].get("content") or ""
    msgs.append({"role": "assistant", "content": c})
    t = d.get("timings") or {}
    return {"t0": t0, "wall_s": round(wall, 3), "gen_tokens": (d.get("usage") or {}).get("completion_tokens"),
            "context": (d.get("usage") or {}).get("prompt_tokens"), "read": t.get("prompt_n"),
            "prompt_ms": t.get("prompt_ms"), "decode_ms": t.get("predicted_ms"), "decode_tps": t.get("predicted_per_second"),
            "sha": hashlib.sha256(c.encode("utf-8")).hexdigest()[:16], "loop": looping(c)}


def run_long(api, model, smi, tag):
    """Two long conversations: A alone (cold read, three follow-ups), B's cold read, then both at once."""
    out = {"solo": [], "duo": []}
    talks = {}
    for who in ("A", "B"):
        talks[who] = []
        r = long_turn(api, model, talks[who], long_text(who) + "\nList the files above, one line each.", 64)
        out["solo"].append(dict(r, talk=who, turn="cold"))
        log("%s %s cold: %s tokens in %s ms" % (tag, who, r["read"], r["prompt_ms"]))
        if who == "A":
            for i, (name, text) in enumerate(LONG_TURNS["A"]):
                r = long_turn(api, model, talks["A"], text % long_log(i + 1) if "%s" in text else text, 400)
                m = metrics_last(api)
                r.update(talk="A", turn=name, drafts_offered=m.get("drafts_offered"), drafts_accepted=m.get("drafts_accepted"),
                         first_s=m.get("first_engine_token_s"), gpu=smi.window(r["t0"], time.time()))
                out["solo"].append(r)
                log("%s A %s: %s new tokens in %s ms, %s tok/s" % (tag, name, r["read"], r["prompt_ms"], r["decode_tps"]))
    errs = []

    def talk(who, turns, seed):
        try:
            for i, (name, text) in enumerate(turns):
                r = long_turn(api, model, talks[who], text % long_log(seed + i) if "%s" in text else text, 400)
                out["duo"].append(dict(r, talk=who, turn=name))
        except Exception as e:      # recorded, the other conversation goes on
            errs.append("%s: %s" % (type(e).__name__, e))
    ths = [threading.Thread(target=talk, args=("A", LONG_TURNS["A2"], 20)), threading.Thread(target=talk, args=("B", LONG_TURNS["B"], 30))]
    t0 = time.time()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    t1 = time.time()
    n = len(LONG_TURNS["A2"]) + len(LONG_TURNS["B"])
    m = metrics_drafts(api, n)
    toks = sum(r["gen_tokens"] or 0 for r in out["duo"])
    out["duo_all"] = {"wall_s": round(t1 - t0, 3), "tokens": toks, "tps": round(toks / (t1 - t0), 2), "errors": errs,
                      "drafts_offered": m.get("drafts_offered"), "drafts_accepted": m.get("drafts_accepted"),
                      "gpu": smi.window(t0, t1)}
    log("%s two conversations: %s tok/s in all, answers and reads together" % (tag, out["duo_all"]["tps"]))
    return out


def long_table(recs):
    """The 'real' stage's table.  One request: total time of A's follow-ups is compared through its two parts, the read
    and the speed of the answer.  Change against base, round by round."""
    def nums(r):
        lg = r.get("long")
        if r.get("error") or not lg:
            return None
        fu = [x for x in lg["solo"] if x["turn"] != "cold"]
        cold = [x for x in lg["solo"] if x["turn"] == "cold" and x.get("prompt_ms")]
        dec = sum(x["decode_ms"] or 0 for x in fu)
        duo = [x for x in lg["duo"] if x.get("decode_tps")]
        return {"one": 1000.0 * sum(x["gen_tokens"] or 0 for x in fu) / dec if dec else None,
                "read": median([x["prompt_ms"] for x in fu]),
                "cold": 1000.0 * sum(x["read"] or 0 for x in cold) / sum(x["prompt_ms"] for x in cold) if cold else None,
                "duo": lg["duo_all"]["tps"], "each": median([x["decode_tps"] for x in duo]),
                "duoread": median([x["prompt_ms"] for x in lg["duo"]]),
                "acc": (100.0 * sum(x["drafts_accepted"] or 0 for x in fu) / (sum(x["drafts_offered"] or 0 for x in fu) or 1)),
                "sha": [x["sha"] for x in fu]}
    per, order = {}, []
    for r in recs:
        if r["arm"] not in per:
            order.append(r["arm"])
            per[r["arm"]] = {}
        v = nums(r)
        if v:
            per[r["arm"]][r["round"]] = v
    f = lambda v: "%.1f" % v if v is not None else "-"
    rows = ["| setting | one request, tok/s | change per round | follow-up read, ms | drafts kept | two requests, tok/s in all "
            "| change per round | tok/s each | follow-up read, ms | first read, tok/s | text = base |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    ref = per.get("base", {})
    for n in order:
        rs = per[n]
        if not rs:
            rows.append("| %s | did not run | | | | | | | | | |" % n)
            continue
        ch = lambda k: " ".join("%+.1f%%" % (100.0 * (rs[i][k] / ref[i][k] - 1)) for i in sorted(rs)
                                if i in ref and rs[i][k] and ref[i][k]) or "-"
        med = lambda k: f(median([v[k] for v in rs.values()]))
        b0 = ref[min(ref)]["sha"] if ref else []
        same = sum(x == y for v in rs.values() for x, y in zip(v["sha"], b0))
        rows.append("| %s | %s | %s | %s | %s%% | %s | %s | %s | %s | %s | %d/%d |" % (
            n, med("one"), ch("one"), med("read"), med("acc"), med("duo"), ch("duo"), med("each"), med("duoread"), med("cold"),
            same, sum(len(v["sha"]) for v in rs.values())))
    return "\n".join(rows) + "\n"


def run_arm(a, base, arm, rnd, out):
    tag = "%s.r%d" % (arm["name"], rnd)
    eng_log = os.path.abspath(os.path.join(out, tag + ".engine.log"))
    srv_log = os.path.join(out, tag + ".server.log")
    cfg_path = os.path.join(out, tag + ".config.json")
    cfg = variant(base, arm, to_container(a, eng_log) if a.container else eng_log)
    with open(cfg_path, "w") as fh:
        json.dump(cfg, fh, indent=1)
    rec = {"arm": arm["name"], "round": rnd, "single": [], "multi": None, "error": None}
    api = Api(a.port, a.api_key)
    api.sample = SAMPLE if a.sample else None
    if a.container:
        srv_host = to_host(a, a.server_log)
        srv_off = file_size(srv_host)
        with open(a.live_config, "w") as fh:          # the container's command reads this file at its start
            json.dump(cfg, fh, indent=1)
        log("restart: podman restart %s (%s)" % (a.container, tag))
        p, f = ContainerProc(a), None
    else:
        p, f = start_server(a, cfg_path, arm, srv_log)
    smi = GpuSampler()
    try:
        err = wait_loaded(api, p, a.load_timeout)
        if err:
            rec["error"] = err
            rec["load_failed"] = True
            log("%s: %s" % (tag, err))
            return rec
        model = api.get("/v1/models")["data"][0]["id"]
        smi.start()
        api.chat(model, "Say hello in one short sentence.", 16)           # warm-up, not recorded
        # a second one that is long enough for every window size: round 10's first recorded request carried about half a
        # second of first-use work and read 10% slow in some starts
        api.chat(model, "Write a short Python function that reverses a linked list, with comments.", 96)
        rec["idle"] = wait_idle(smi, tag)
        for name, text in PROMPTS:
            for rep in range(a.reps):
                t0 = time.time()
                d, wall = api.chat(model, text, a.max_tokens)
                t1 = time.time()
                m = metrics_last(api)
                t = d.get("timings") or {}
                content = (d["choices"][0]["message"].get("content") or "")
                rec["single"].append({
                    "prompt": name, "rep": rep, "gen_tokens": d.get("usage", {}).get("completion_tokens"),
                    "decode_tps": t.get("predicted_per_second"), "wall_s": round(wall, 2),
                    "drafts_offered": m.get("drafts_offered"), "drafts_accepted": m.get("drafts_accepted"),
                    "sha": hashlib.sha256(content.encode("utf-8")).hexdigest()[:16], "loop": looping(content),
                    "gpu": smi.window(t0, t1)})
                log("%s %s#%d: %s tok/s" % (tag, name, rep, t.get("predicted_per_second")))
        counts = [n for n in (arm.get("streams") or a.streams) if n > 1]
        rec["multi_more"] = []
        for ns in counts:
            res = [None] * ns
            def one(i):
                name, text = PROMPTS[i % len(PROMPTS)]
                try:
                    res[i] = api.chat(model, text + " (variant %d)" % i, a.max_tokens)
                except Exception as e:      # recorded, the other streams go on
                    res[i] = e
            ths = [threading.Thread(target=one, args=(i,)) for i in range(ns)]
            t0 = time.time()
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            t1 = time.time()
            toks, per, errs, shas, loops = 0, [], 0, [], 0
            for r in res:
                if isinstance(r, tuple):
                    toks += r[0].get("usage", {}).get("completion_tokens") or 0
                    per.append((r[0].get("timings") or {}).get("predicted_per_second"))
                    c = (r[0]["choices"][0]["message"].get("content") or "")
                    shas.append(hashlib.sha256(c.encode("utf-8")).hexdigest()[:16])
                    loops += looping(c)
                else:
                    errs += 1
                    shas.append(None)
            m = metrics_drafts(api, ns)
            mrec = {"streams": ns, "tokens": toks, "wall_s": round(t1 - t0, 2),
                    "aggregate_tps": round(toks / (t1 - t0), 2) if t1 > t0 else None,
                    "per_stream_tps": per, "errors": errs, "sha": shas, "loops": loops, "gpu": smi.window(t0, t1),
                    "drafts_offered": m.get("drafts_offered"), "drafts_accepted": m.get("drafts_accepted")}
            if rec.get("multi") is None:
                rec["multi"] = mrec
            else:
                rec["multi_more"].append(mrec)
            log("%s %d streams: %s tok/s aggregate" % (tag, ns, mrec["aggregate_tps"]))
        if a.long:
            rec["long"] = run_long(api, model, smi, tag)
    except Exception as e:
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        log("%s: %s" % (tag, rec["error"]))
    finally:
        smi.stop()
        if a.container:
            copy_tail(srv_host, srv_off, srv_log)
        else:
            stop_server(p, f)
        rec["engine_lines"] = engine_lines(eng_log, srv_log)
    return rec


def wait_idle(smi, tag, tries=8):
    """The cards' load with no request of ours running.  Somebody else's requests make a run useless (round 10 lost its first
    round that way), so this waits for quiet cards, up to about half a minute, and records what it saw."""
    seen = {}
    for i in range(tries):
        time.sleep(1.0)
        t0 = time.time()
        time.sleep(3.0)
        seen = smi.window(t0, time.time())
        busy = [k for k, v in seen.items() if v["util_mean"] > 20]
        if not busy:
            return {"busy": False, "waited_s": 4 * i, "gpu": seen}
        log("%s: cards %s are busy with no test request running (try %d of %d): is another client using the server?"
            % (tag, ",".join(busy), i + 1, tries))
    log("%s: WARNING: the cards never went quiet; this run's numbers may be disturbed" % tag)
    return {"busy": True, "waited_s": 4 * tries, "gpu": seen}


def engine_lines(*paths):
    keep = []
    for path in paths:
        try:
            with open(path, "r", errors="replace") as fh:
                for line in fh:
                    if any(k in line for k in LOG_KEYS):
                        keep.append(line.rstrip()[:4000])
        except (IOError, OSError):
            pass
    # the start lines once, the timing lines all (one per request)
    seen, out = set(), []
    for line in keep:
        if "decode timing" in line or "GPU stages" in line or line not in seen:
            out.append(line)
            seen.add(line)
    return out[-300:]


# ---------------------------------------------------------------- summary
def median(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def arm_stats(recs, name, base_single, base_multi):
    rs = [r for r in recs if r["arm"] == name]
    ok = [r for r in rs if not r.get("error")]
    singles = [s for r in ok for s in r["single"]]
    st = {"n": len(rs), "ok": len(ok), "single": median([s["decode_tps"] for s in singles]),
          "per_prompt": [(pn, median([s["decode_tps"] for s in singles if s["prompt"] == pn])) for pn, _ in PROMPTS]}
    off = sum(s["drafts_offered"] or 0 for s in singles)
    acc = sum(s["drafts_accepted"] or 0 for s in singles)
    st["accept"] = 100.0 * acc / off if off else None
    util, mutil, mem = {}, {}, {}
    for s in singles:
        for g, v in s["gpu"].items():
            util.setdefault(g, []).append(v["util_mean"])
            mem[g] = max(mem.get(g, 0), v["mem_max_mib"])
    for r in ok:
        for mm in [r.get("multi")] + list(r.get("multi_more") or []):
            for g, v in ((mm or {}).get("gpu") or {}).items():
                mem[g] = max(mem.get(g, 0), v["mem_max_mib"])
        for g, v in ((r.get("multi") or {}).get("gpu") or {}).items():
            mutil.setdefault(g, []).append(v["util_mean"])
    st["util"], st["mutil"], st["mem"] = util, mutil, mem
    same = [s["sha"] == base_single.get((s["prompt"], s["rep"])) for s in singles if (s["prompt"], s["rep"]) in base_single]
    st["same"] = (sum(same), len(same))
    msame = []
    for r in ok:
        mm = r.get("multi") or {}
        for i, h in enumerate(mm.get("sha") or []):
            if h is not None and (mm.get("streams"), i) in base_multi:
                msame.append(h == base_multi[(mm.get("streams"), i)])
    st["msame"] = (sum(msame), len(msame))
    st["agg"] = median([r["multi"]["aggregate_tps"] for r in ok if r.get("multi")])
    moff = sum((r.get("multi") or {}).get("drafts_offered") or 0 for r in ok)
    macc = sum((r.get("multi") or {}).get("drafts_accepted") or 0 for r in ok)
    st["maccept"] = (100.0 * macc / moff) if moff else None
    more = {}
    for r in ok:
        for mm in r.get("multi_more") or []:
            more.setdefault(mm["streams"], []).append(mm["aggregate_tps"])
    st["more"] = dict((k, median(v)) for k, v in more.items())
    return st


def base_hashes(recs):
    bs, bm = {}, {}
    for r in recs:
        if r["arm"] == "base" and not r.get("error"):
            for s in r["single"]:
                bs.setdefault((s["prompt"], s["rep"]), s["sha"])
            mm = r.get("multi") or {}
            for i, h in enumerate(mm.get("sha") or []):
                if h is not None:
                    bm.setdefault((mm.get("streams"), i), h)
    return bs, bm


def loop_count(r):
    """How many answers of one start repeat themselves without end."""
    n = sum(bool(x.get("loop")) for x in r.get("single") or [])
    n += sum(m.get("loops") or 0 for m in [r.get("multi") or {}] + list(r.get("multi_more") or []))
    lg = r.get("long") or {}
    return n + sum(bool(x.get("loop")) for k in ("solo", "duo") for x in lg.get(k) or [])


def summarize(recs, out):
    arms = []
    for r in recs:
        if r["arm"] not in arms:
            arms.append(r["arm"])
    bs, bm = base_hashes(recs)
    fmt = lambda v: "%.1f" % v if v is not None else "-"
    pct = lambda d: " / ".join("%s:%.0f%%" % (g, sum(v) / len(v)) for g, v in sorted(d.items())) or "-"
    rows = ["| arm | starts ok | single-stream tok/s (median) | per prompt | draft accept | GPU util per card (one stream) "
            "| max MiB per card | text = base | 4-stream aggregate (median) | GPU util per card (4 streams) "
            "| 4-stream draft accept | 4-stream text = base | other stream counts |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in arms:
        st = arm_stats(recs, name, bs, bm)
        rows.append("| %s | %d/%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, st["ok"], st["n"], fmt(st["single"]), ", ".join("%s %s" % (pn, fmt(v)) for pn, v in st["per_prompt"]),
            "%.0f%%" % st["accept"] if st["accept"] is not None else "-", pct(st["util"]),
            " / ".join("%s:%.0f" % (g, m) for g, m in sorted(st["mem"].items())) or "-",
            "%d/%d" % st["same"] if st["same"][1] else "-", fmt(st["agg"]), pct(st["mutil"]),
            "%.0f%%" % st["maccept"] if st["maccept"] is not None else "-",
            "%d/%d" % st["msame"] if st["msame"][1] else "-",
            ", ".join("%d: %s" % (k, fmt(v)) for k, v in sorted(st["more"].items())) or "-"))
    errs = ["- %s round %d: %s" % (r["arm"], r["round"], r["error"]) for r in recs if r.get("error")]
    bad = ["%s round %d: %d" % (r["arm"], r["round"], loop_count(r)) for r in recs if loop_count(r)]
    rows += ["", "Answers that repeat themselves without end: " + ("; ".join(bad) if bad else "none")]
    if any(r.get("long") for r in recs):
        rows += ["", long_table(recs)]
    text = "\n".join(rows) + ("\n\nFailed starts or runs:\n" + "\n".join(errs) if errs else "") + "\n"
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write(text)
    return text


def load_recs(path):
    recs = []
    try:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except ValueError:
                        pass
    except (IOError, OSError):
        pass
    return recs


def pick_best(folder, by):
    """The arm of an earlier run with the highest median 4-stream aggregate, among the arms that started every time
    and gave base's text, one stream and 4 streams.  Returns (arm definition, why)."""
    recs = load_recs(os.path.join(folder, "results.jsonl"))
    if not recs:
        return None, "no results in %s" % folder
    bs, bm = base_hashes(recs)
    cands = []
    for name in sorted(set(r["arm"] for r in recs)):
        st = arm_stats(recs, name, bs, bm)
        if name not in by or st["ok"] < st["n"] or st["agg"] is None:
            continue
        if st["same"][0] < st["same"][1] or st["msame"][0] < st["msame"][1]:
            continue
        cands.append((st["agg"], name))
    if not cands:
        return None, "no arm of %s qualified" % folder
    cands.sort(reverse=True)
    return by[cands[0][1]], "best of %s: %s" % (folder, ", ".join("%s %.1f" % (n, v) for v, n in cands))


def speed(rec):
    """One arm run as two numbers: one stream (harmonic mean over the prompts of each prompt's best repeat), 4 streams."""
    best = {}
    for s in rec["single"]:
        if s["decode_tps"]:
            best[s["prompt"]] = max(best.get(s["prompt"], 0), s["decode_tps"])
    one = len(best) / sum(1.0 / v for v in best.values()) if best else None
    return one, (rec.get("multi") or {}).get("aggregate_tps")


def build_stacks(folder):
    """The screened switches worth keeping, from a finished 'screen' run.  Kept: faster than s12 in every round for one
    stream (median +0.5% or more) or for 4 streams (+1.5% or more), and not slower in the other (-0.5% / -2%).
    'exact' also asks for base's text.  Returns (stacks, table)."""
    recs = load_recs(os.path.join(folder, "results.jsonl"))
    bs, bm = base_hashes(recs)
    ref = dict((r["round"], speed(r)) for r in recs if r["arm"] == "s12" and not r.get("error"))
    rows, keep = [], {"exact": [], "any": []}
    for arm in [a for a in ARMS if a.get("screen")]:
        rs = [r for r in recs if r["arm"] == arm["name"]]
        ok = [r for r in rs if not r.get("error") and r["round"] in ref]
        if not ok or len(ok) < len(rs):
            rows.append("| %s | %s | failed or not run | | | |" % (arm["name"], json.dumps(arm["env"])))
            continue
        d = [[], []]
        for r in ok:
            v = speed(r)
            for k in (0, 1):
                if v[k] and ref[r["round"]][k]:
                    d[k].append(100.0 * (v[k] / ref[r["round"]][k] - 1.0))
        m = [median(x) if x else 0.0 for x in d]
        st = arm_stats(recs, arm["name"], bs, bm)
        same = st["same"][0] == st["same"][1] and st["msame"][0] == st["msame"][1]
        win1 = bool(d[0]) and min(d[0]) > 0 and m[0] >= 0.5
        win4 = bool(d[1]) and min(d[1]) > 0 and m[1] >= 1.5
        good = (win1 or win4) and m[0] > -0.5 and m[1] > -2.0
        if good:
            gain = m[0] + m[1]
            keep["any"].append((gain, arm))
            if same:
                keep["exact"].append((gain, arm))
        rows.append("| %s | %s | %+.1f%% | %+.1f%% | %s | %s |" % (arm["name"], json.dumps(arm["env"]), m[0], m[1],
                                                                "same" if same else "differs", "kept" if good else "-"))
    stacks = {}
    for kind, xs in keep.items():
        xs.sort(key=lambda x: -x[0])
        groups, env, names = set(), {}, []
        for _, arm in xs:
            if arm.get("group") in groups and arm.get("group"):
                continue
            groups.add(arm.get("group"))
            env.update(arm["env"])
            names.append(arm["name"])
        stacks[kind] = {"name": "+".join(names) or "nothing", "why": "", "layer_split": "12,24,36", "env": env}
    table = ["| switch | setting | one stream | 4 streams | text | |", "|---|---|---|---|---|---|"] + rows
    table += ["", "stack (text kept): %s" % stacks["exact"]["name"], "stack_any: %s" % stacks["any"]["name"]]
    return stacks, "\n".join(table) + "\n"


def pack(dest, folders):
    """One archive with what to send back: summaries, results, console logs, the start lines of failed arms.
    No configs (they hold the API key) and no answer text."""
    import tarfile
    with tarfile.open(dest, "w:gz") as tar:
        for f in folders:
            if not os.path.isdir(f):
                continue
            base = os.path.basename(os.path.normpath(f))
            for n in ("summary.md", "results.jsonl", "best.txt", "stack.md"):
                p = os.path.join(f, n)
                if os.path.isfile(p):
                    tar.add(p, arcname=os.path.join(base, n))
            failed = set("%s.r%d" % (r["arm"], r["round"]) for r in load_recs(os.path.join(f, "results.jsonl"))
                         if r.get("error"))
            for tag in sorted(failed):
                for kind in ("engine", "server"):
                    p = os.path.join(f, "%s.%s.log" % (tag, kind))
                    if os.path.isfile(p):
                        tail = os.path.join(f, "%s.%s.tail.txt" % (tag, kind))
                        with open(p, "r", errors="replace") as src:
                            lines = src.readlines()[-400:]
                        with open(tail, "w") as dst:
                            dst.writelines(lines)
                        tar.add(tail, arcname=os.path.join(base, os.path.basename(tail)))
            # the first arm's start lines: the layer split, the slots, the drafters
            for n in sorted(os.listdir(f)):
                if n.endswith(".out"):
                    tar.add(os.path.join(f, n), arcname=os.path.join(base, n))
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="the box's run config (strata-*.json) that the server runs today")
    ap.add_argument("--python", default=sys.executable, help="the interpreter that runs server.py on this box (3.10+)")
    ap.add_argument("--server", default=None, help="server.py to start (default: <config cwd>/serve/server.py if it "
                                                   "exists, else this checkout's terminal/serve/server.py)")
    ap.add_argument("--out", default="a16-ab", help="folder for variant configs, logs and results (made if missing)")
    ap.add_argument("--arms", default=DEFAULT_ARMS, help="comma list (default: %(default)s); 'all' for every arm")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=1, help="repeats of each prompt per start")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--streams", default="4", help="concurrent requests for the aggregate test, a comma list "
                                                  "(default 4; 1 = skip); an arm may set its own")
    ap.add_argument("--stage", default=None, help="run a named stage's arms instead of --arms: %s" % ", ".join(sorted(STAGES)))
    ap.add_argument("--best-from", default=None, help="a finished run's folder: the 'best*' and 'prof_best' arms are "
                                                     "built on its arm with the highest 4-stream aggregate")
    ap.add_argument("--stack-from", default=None, help="a finished 'screen' run's folder: the stack arms combine its winners")
    ap.add_argument("--resume", action="store_true", help="keep the arms and rounds already in --out/results.jsonl "
                                                         "that ran without error, run only the rest")
    ap.add_argument("--pack", nargs="+", metavar=("ARCHIVE", "FOLDER"), default=None,
                    help="write ARCHIVE (.tar.gz) with what to send back from the run FOLDERs, then exit")
    ap.add_argument("--long", action="store_true", help="also run two long conversations (about 100K and 55K tokens of "
                                                       "Python source): follow-ups one at a time, then both at once")
    ap.add_argument("--sample", action="store_true", help="requests with a temperature, top-p, a repetition penalty and a "
                                                         "fixed seed (%s) instead of temperature 0" % json.dumps(SAMPLE))
    ap.add_argument("--port", type=int, default=18095, help="a free port (not the production server's)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""))
    ap.add_argument("--load-timeout", type=int, default=1800)
    ap.add_argument("--stop-after-failed-starts", type=int, default=0, metavar="N",
                    help="stop the run when N settings in a row do not start (0 = never; 'base' is not counted)")
    ap.add_argument("--server-arg", action="append", default=[], help="extra server.py flag for every arm (repeatable)")
    ap.add_argument("--container", default=None,
                    help="container mode: the podman container that runs the server.  Each arm's config is written over "
                         "--live-config and the container is restarted; the original is restored and restarted at the end "
                         "(also after Ctrl-C or an error).  The production server is down while this runs")
    ap.add_argument("--live-config", default=None, help="container mode: the host path of the config the container reads "
                                                       "(default: --config)")
    ap.add_argument("--map", action="append", default=[], metavar="CONTAINER_DIR=HOST_DIR",
                    help="container mode: a mount, e.g. /data=/opt/.../Strata-data (repeatable); --out must be inside one")
    ap.add_argument("--server-log", default="/data/server.log", help="container mode: the server's log, container path")
    ap.add_argument("--engine", default="strata", help=argparse.SUPPRESS)   # "mock": a dry run of this script without a GPU
    ap.add_argument("--list", action="store_true", help="print the arms and exit")
    a = ap.parse_args()
    if a.pack:
        if len(a.pack) < 2:
            ap.error("--pack ARCHIVE FOLDER [FOLDER ...]")
        print(pack(a.pack[0], a.pack[1:]))
        return 0
    try:
        a.streams = [int(x) for x in str(a.streams).split(",") if x.strip()]
    except ValueError:
        ap.error("--streams: a comma list of numbers")
    if a.list:
        for arm in ARMS:
            sets = dict((k, arm[k]) for k in ("args_add", "env", "gpu_keep", "layer_split", "cfg", "streams", "on_best")
                        if k in arm)
            print("%-14s %s\n%14s %s" % (arm["name"], arm["why"], "", json.dumps(sets)))
        return 0
    if not a.config:
        ap.error("--config is required")
    a.out = os.path.abspath(a.out)
    with open(a.config) as fh:
        base = json.load(fh)
    a.maps = [tuple(m.split("=", 1)) for m in a.map if "=" in m]
    if a.container:
        a.live_config = os.path.abspath(a.live_config or a.config)
        if to_container(a, a.out) is None:
            ap.error("container mode: --out (%s) must be inside a --map host dir, so the engine can write its logs there" % a.out)
        if "--port" not in sys.argv:
            a.port = int(base.get("port") or a.port)
        with open(a.live_config, "rb") as fh:
            a.original_bytes = fh.read()
        # a run stopped with kill -9 leaves a variant in the live config: never take that for the original
        if re.search(r"\.r[0-9]+\.engine\.log", str(base.get("log") or "")) or (base.get("env") or {}).get("STRATA_DECODE_TIMING") == "1":
            ap.error("the live config %s looks like one of this harness's variants (its log is an arm's engine log, or "
                     "STRATA_DECODE_TIMING=1 is set). Put the original back first: original-config.json in the last "
                     "run's folder, then podman restart %s" % (a.live_config, a.container))
    if not a.server:      # the config's own terminal (a container's /host/engines/terminal-latest), else this checkout's
        own = os.path.join(base.get("cwd") or "", "serve", "server.py")
        a.server = own if base.get("cwd") and os.path.isfile(own) else os.path.join(ROOT, "terminal", "serve", "server.py")
    a.server = os.path.abspath(a.server)
    log("server: %s" % a.server)
    if a.stage and a.stage not in STAGES:
        ap.error("unknown stage %s (%s)" % (a.stage, ", ".join(sorted(STAGES))))
    arms_text = STAGES[a.stage] if a.stage else a.arms
    names = [x["name"] for x in ARMS] if arms_text == "all" else [x.strip() for x in arms_text.split(",") if x.strip()]
    by = dict((x["name"], x) for x in ARMS)
    bad = [n for n in names if n not in by]
    if bad:
        ap.error("unknown arm(s): %s (see --list)" % ", ".join(bad))
    if "base" not in names:
        names.insert(0, "base")             # the text check and the comparison need it
    if not os.path.isdir(a.out):
        os.makedirs(a.out)
    best = None
    if any(by[n].get("on_best") for n in names):
        best, why = pick_best(os.path.abspath(a.best_from), by) if a.best_from else (None, "no --best-from given")
        with open(os.path.join(a.out, "best.txt"), "w") as fh:
            fh.write("%s\nchosen: %s\n" % (why, best["name"] if best else "none"))
        log(why)
        if best is None:
            log("no best arm: the arms built on it are left out")
            names = [n for n in names if not by[n].get("on_best")]
        else:
            log("best arm: %s" % best["name"])
    arm_of = dict((n, overlay(best, by[n])) for n in names)
    if any(by[n].get("on_stack") for n in names):
        if not a.stack_from:
            ap.error("the stack arms need --stack-from FOLDER (a finished 'screen' run)")
        stacks, table = build_stacks(os.path.abspath(a.stack_from))
        with open(os.path.join(a.out, "stack.md"), "w") as fh:
            fh.write(table)
        log("screen result:\n" + table)
        if not stacks["exact"]["env"]:
            names = [n for n in names if by[n].get("on_stack") != "exact"]
        if stacks["any"]["env"] == stacks["exact"]["env"] or not stacks["any"]["env"]:
            names = [n for n in names if by[n].get("on_stack") != "any"]
        for n in names:
            if by[n].get("on_stack"):
                arm_of[n] = overlay(stacks[by[n]["on_stack"]], dict(by[n], on_best=True))
    if a.stage == "real":         # the reference has the split round 4 picked, whatever the live config says
        arm_of["base"] = dict(arm_of["base"], layer_split="12,24,36")
    if a.stage == "load":         # ... and here round 6's best setting, on the engine the live config names
        arm_of["base"] = dict(load_arm("base", "round 6's r_pm2", S11, 2, new=False))
    if a.stage == "head":         # ... and here the settings of 2026-12-12, on the engine the live config names
        arm_of["base"] = head_arm("base", "the live settings: 12 / 12 / 12 / 4, up to 2 drafts per slot", new=False)
    for n in list(names):
        need = arm_of[n].get("needs")
        if need and not os.path.isfile(to_host(a, need)):
            log("%s is left out: %s is not there" % (n, to_host(a, need)))
            names.remove(n)
    res_path = os.path.join(a.out, "results.jsonl")
    recs = load_recs(res_path) if a.resume else []
    recs = [r for r in recs if not r.get("error")]
    done = set((r["arm"], r["round"]) for r in recs)
    done |= set((n, rnd) for n in names for rnd in range(arm_of[n].get("rounds", a.rounds), a.rounds))
    if all((n, rnd) in done for rnd in range(a.rounds) for n in names):
        log("every arm and round is already in %s: nothing to run" % res_path)
        print(summarize(recs, a.out) if recs else "")
        return 0
    if a.resume:
        log("resume: %d arm runs kept from %s" % (len(recs), res_path))
        with open(res_path, "w") as fh:      # the failed ones are run again
            for r in recs:
                fh.write(json.dumps(r) + "\n")
    if a.container:
        oc = os.path.join(a.out, "original-config.json")
        if not os.path.exists(oc):           # a resumed run keeps the first copy
            with open(oc, "wb") as fh:
                fh.write(a.original_bytes)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        signal.signal(signal.SIGHUP, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        failed_starts = 0       # in a row, the live settings ("base") not counted
        for rnd in range(a.rounds):
            order = names[rnd % len(names):] + names[:rnd % len(names)]
            for n in order:
                if (n, rnd) in done:
                    continue
                rec = run_arm(a, base, arm_of[n], rnd, a.out)
                recs.append(rec)
                with open(res_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                summarize(recs, a.out)
                if n != "base":
                    failed_starts = failed_starts + 1 if rec.get("load_failed") else 0
                if a.stop_after_failed_starts and failed_starts >= a.stop_after_failed_starts:
                    # every further start would wait as long with production down: stop, the reason is in the engine logs
                    log("STOPPED EARLY: %d settings in a row did not start (%s). The rest is not run. Send the results back as they are."
                        % (failed_starts, rec.get("error")))
                    raise KeyboardInterrupt()
    except KeyboardInterrupt:
        log("interrupted: keeping what was measured")
    finally:
        if a.container:
            restore_container(a)
    if not recs:
        return 1
    print(summarize(recs, a.out))
    log("results: %s, summary: %s" % (res_path, os.path.join(a.out, "summary.md")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
