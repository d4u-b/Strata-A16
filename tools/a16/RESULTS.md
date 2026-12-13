# A16 results so far

> **Do not use `STRATA_VHEAD_BITPLANE=1`.** On the server it produced "TheTheThe..." (reported 2026-12-12). Rounds 5 to 7 recommend
> it below, and that advice is wrong. Every test here ran at temperature 0 without penalties, and only that case is safe.
>
> Confirmed: without the switch the text is normal again (same server, same day).
>
> Cause, from reading the code of 0.1.77 and 0.1.78 (`engine/src/core/verify.cpp`), not reproduced on a GPU: this head picks the top token
> without writing the full list of scores. Requests with a temperature or a penalty draw from that list. With one request it is
> filled in once (`ensure_head_logits`), then the flag that asks for it is cleared and the recorded window never sets it
> again. With several requests (`sample_rows`) it is never filled in. So the sampler draws from old scores. Filling the list
> in each time would fix the text, but costs the full head again, so it would bring no speed for such requests.
>
> All speeds of rounds 6 and 7 other than `base` of round 6 were measured with this head on. Without it expect a few percent less
> (round 5: 4.8% for one stream). The split 12 / 12 / 12 / 4 does not depend on it. `STRATA_PIPED_MTP=2` was not tested here with a temperature.

Box: 4x NVIDIA A16 dies (sm_86, 10 SMs each), engine 0.1.77, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, `--spec 3 --spec-min-p 0.5`,
int8 KV. Short prompts, 256 tokens per answer, greedy. Median of 2 rounds on 2026-12-12 (round 4). Long prompts were not
measured.

## The split and the number of slots

| setting | one stream, tok/s | 4 streams, tok/s in all | 8 streams | text = base |
|---|---|---|---|---|
| `base` (auto: 10 / 10 / 10 / 10 layers) | 55.1 | 79.1 | - | yes |
| 11 / 11 / 11 / 7 | 55.0 | 89.9 | - | yes |
| **12 / 12 / 12 / 4** | 55.1 | **100.9 (+28%)** | - | yes |
| 12 / 13 / 13 / 2 | 55.2 | 95.9 | - | yes |
| 13 / 13 / 13 / 1 | 55.0 | 100.0 | - | yes |
| 12 / 12 / 12 / 4, `parallel: 8` | 54.8 | 103.0 | **149.8** (156.8 and 142.9) | yes (8 streams: no base to compare) |

## What did not pay

- **Drafts in the stream groups** (`STRATA_PIPED_MTP=1`): +2% to +4% on the best splits, and the 4-stream text changed, also
  from one run to the next. `=2` was slower.
- **P2P hand-off:** +1.5%, inside the noise. It is measured again in round 5.
- **Draft window** (`--spec 2`, `4`, `--spec-min-p 0.3`, `0.7`, `STRATA_SPEC_COST`): none faster for one stream.
- **The host thread's core** (`hc_last`): 55.1 against 55.0. CPU pinning is not the limit.

Greedy text depends on how many tokens a window checks at once: every changed draft window (`--spec 2`, `4`, ...) also
changed the text. So a changed text alone does not prove a fault in a drafting switch. It does mean the output is not
identical to today's.

## Where one stream's time goes

From the engine's timers, "code" prompt: 40.0 ms per window, 2.44 tokens per window (the other two prompts: 34.8 ms and
1.62 tokens, 38.8 ms and 2.13). An earlier estimate here of 63 ms and 3.3 tokens was wrong.

| part | ms per window |
|---|---|
| check of the window on the 4 cards (layers and output head) | 34.5 |
| draft chain | 4.6 |
| commit | 0.9 |

Kernel shares inside the check (profile run, 36.5 ms of GPU time): experts 11.2 ms (31%), dense query/key/value matrices
6.2 ms (17%), output head 4.4 ms (12%). The draft chain spends 1.6 of its 2.3 ms per step on its own, smaller head.

The output head reads 398 MiB in 3.8 ms for one token: about 109 GB/s, on a card rated at 200 GB/s.

## Two limits outside the engine

- **Power.** With 4 streams the cards reach 62 to 67 W against a 62.5 W limit, and the clock falls from 1755 MHz to as low
  as 1335 MHz. Only an administrator could change that, and the card may not allow it.
- **One stream uses one card at a time**, so no split can make it faster. Only cheaper kernels can.

## Round 5: the engine's own switches (2026-12-12)

22 switches, each alone on 12 / 12 / 12 / 4, two rounds, then the winners together. Same short prompts.

- **One switch is worth turning on: `STRATA_VHEAD_BITPLANE=1`.** A window takes 36.5 ms instead of 38.0. One stream
  55.4 -> 57.9 tok/s (+4.8%), 4 streams 100.3 -> 105.6 (+5.3%), faster in both rounds, text identical (12 of 12 and 8 of 8).
  It takes about 280 MiB on the last card.
- **`STRATA_QSA_SPLIT_ATTN` and `STRATA_Q8_INPLACE` looked faster (+3.5%, +4.2%) and are not.** They changed the text, and
  the new text happened to accept more drafts. Their windows are not shorter (38.7 and 38.3 ms against 38.0).
- **The other 19 gave nothing** beyond the noise. 4 streams vary by up to 6% from one start to the next. Two defaults are
  confirmed: `STRATA_EXP_MODE=0` costs 16%, `STRATA_MMVQ_IL=0` costs 4%.
- **The winners together were no faster than the bit-plane head alone:** 58.5 and 104.3 tok/s. With 8 slots, 8 streams gave
  142 against 148 without them, inside the noise.

### The 4-stream number counts the prompts too

The four streams of one run decoded at about 27, 30, 34 and 38 tok/s each. That fits requests whose prompts are read one
after another at the start, about 0.8 s each (derived from the speeds, not timed). The last one, with all four running, shows
about 150 tok/s in all. So the 100 tok/s above is prompt reading and decoding together.

With the bit-plane head the last card is busy 46% of the time instead of 70%. Its windows take 4.25 ms, those of the others
6.4 ms. So 11 / 11 / 11 / 7 should now balance better. Round 6 measures it.

## What the box really does

From the server's own `/metrics` (`a16-history.json`, 244 requests, before the new split):

- A prompt is 118,000 tokens on average and 97% of it is reused.
- 566,000 tokens came out in 11,299 s of decoding: 50 tok/s. Prompt reading took 717 s, 6% of the two together.
- 77% of the drafts were kept (67% in the test prompts here).
- The number of drafts suggests that most tokens came while one request ran (an estimate: several at once run no drafts).
- In the last 12 requests two usually ran at once, each at about 38 tok/s.
- Reading 13 new tokens took 0.94 s, and 24 took 0.72 s.

Rounds 3 to 5 used short prompts, one stream and four or more. They did not measure this use. Round 6 does.

## Round 6: long conversations (2026-12-12)

14 settings, two rounds (the profile one round), no failures. Conversation A is about 82,000 tokens, B about 52,000. Follow-ups
of up to 400 tokens, greedy: three in A alone, then two in each at the same time. "Two requests" is all their output divided by the wall
time, reading included. The bit-plane head is on in every row but `base`.

| setting | one request, tok/s | two requests, tok/s in all | 4 short streams, tok/s in all | first read, tok/s |
|---|---|---|---|---|
| `base` (12 / 12 / 12 / 4) | 56.8 | 62.2 | 100.2 | 2064 |
| `r_bp`, same split | 59.2 (+4.3%, +4.4%) | 66.0 (+6.6%, +5.5%) | 107.5 | 2040 |
| `r_bp11` (11 / 11 / 11 / 7) | 55.7 | 64.0 | 108.8 | 2292 |
| `r_pm1` (= `r_bp11` + 1 draft per slot) | 55.6 | 72.5 (+20.0%, +13.0%) | 102.1 | 2318 |
| **`r_pm2`** (= `r_bp11` + up to 2 drafts per slot) | 56.2 | **78.2 (+25.4%, +25.9%)** | **91.4** | 2361 |

Changes are against `base` in the same round.

- **Drafts for two requests pay: `STRATA_PIPED_MTP=2` with `--batch-mtp`.** +25% over `base` in both rounds, +22% over the same
  split without drafts. 78% of the drafts were kept. With 4 short streams it costs 16% against `r_bp11`.
- **The bit-plane head holds at long context:** windows of 42.5 to 44.3 ms instead of 44.3 to 46.3, text identical (6 of 6).
- **The split does not change one request's speed.** Window times on the two splits are equal for equal windows. The lower
  one-request numbers of 11 / 11 / 11 / 7 come from a different text with fewer accepted drafts. Why the text differs from
  `base` at 82,000 tokens is not known. 11 / 11 / 11 / 7 read the long prompts about 12% faster in every setting that used it.
- **Long context is cheap.** A one-token window takes 23.1 ms at 82,000 tokens and 21.4 ms on a short prompt.
- **Not worth it:** `STRATA_SLOT_READ` (one 750-token follow-up took 8.6 s instead of 1.5 s, in both rounds; with
  `_AHEAD` 3.4 to 3.7 s), `STRATA_PIPED_CONCURRENT`, `--spec 4`, `--spec 5`, `--lookup-max-t 8`, `--lookup-chain 2`.
- **DFlash2 runs, with mixed results:** 59.0 tok/s at long context, but 53.8 against 57.8 on short prompts. It drafts for
  one request only.

Where the cards' time goes at 82,000 tokens (kernel profile, 34.0 ms per window, all four cards together): experts 9.9, the
GDN layers' q8 + qkv products 4.6, output head 2.3, output projections 2.3, shared expert 1.8, attention 1.4. The rest is spread
over many small steps. Drafting adds about 6 ms per window on top.

Not tested: `STRATA_PIPED_MTP=2` on 12 / 12 / 12 / 4. With drafts the last card is the busiest (54% against 36%), so that
split may suit two requests better. Three requests at once were not tested either.

## The links between the cards (`pcie_probe.py`, 2026-12-12)

Direct copies work between all four cards. One copy: 9.0 us for 8 KiB, 12.7 us for 32 KiB, 6.56 GB/s for 16 MiB; through RAM
about twice as long. All pairs are equal. One exchange of 24 KiB from every card to every other: 42.9 us on the cards alone,
85.2 us with Python queueing the steps (59.3 and 138.6 us through RAM).

So the links would allow a tensor split. The work sets the limit. Estimates, nothing built, from round 6's profile (about 43 ms
per window at 82,000 tokens with the draft layer, 2 exchanges per layer or 1 for the experts alone, perfect balance):

| divided over the cards | part of the window | window | one request |
|---|---|---|---|
| experts only | 9.9 ms | 37.3 to 39.0 ms | x1.10 to x1.15 |
| experts, shared expert, q8 + qkv products, output projections, head | 20.9 ms | 30.8 to 34.1 ms | x1.26 to x1.40 |

Two requests already keep more than one card busy, so they would gain less.

**Correction (2026-12-12):** "perfect balance" is too kind to the experts. With random routing (a simulation, 8 of 256 experts on 4
cards), the busiest card computes 36% to 44% of them for 1 to 3 tokens, not 25%. With 40 exchanges of 43 to 85 us that leaves
about x1.05 to x1.11 for the experts alone.

The output heads are the better first step: one exchange per head instead of 40, and rows divide evenly. Estimate: the main head
from about 4 ms to 1.5 ms, the draft head about 1 ms less per step, so about x1.1 for one request. Built as `STRATA_HEAD_SPLIT`
(`head-split.patch`), not run on a GPU yet. Round 8 measures it.

## Round 7: drafts that follow the load (2026-12-12)

8 settings, two rounds, no failures. All use the bit-plane head. `base` runs engine 0.1.77, the others 0.1.78 with the patch
`piped-mtp-load.patch` (`STRATA_PIPED_MTP_LOAD`: the most drafts per slot with 1, 2, 3, 4 slots running). Tok/s in all, median of 2.

| setting | one long | two long | 2 short | 3 short | 4 short | first read |
|---|---|---|---|---|---|---|
| `base`: 11 / 11 / 11 / 7, 2 drafts | 56.2 | 77.2 | 83.3 | 119.6 | 94.1 | 2312 |
| `l_new`: the same on 0.1.78 | 56.3 | 79.0 | 86.0 | 112.9 | 91.3 | 2268 |
| **`l_s12`: 12 / 12 / 12 / 4, 2 drafts** | **59.1** | **76.0** | 83.9 | 120.0 | **106.3** | 2032 |
| `l_one`: 12 / 12 / 12 / 4, 1 draft | 59.2 | 73.0 | 86.7 | 127.2 | 105.5 | 2059 |
| `l_none`: 12 / 12 / 12 / 4, no drafts | 59.2 | 66.5 | 87.6 | 119.6 | 107.2 | 2049 |
| `l_load`: 12 / 12 / 12 / 4, patch 2,2,1,0 | 59.2 | 75.7 | 82.3 | 127.5 | 96.9 | 2075 |
| `l_load1`: 12 / 12 / 12 / 4, patch 2,2,1,1 | 59.3 | 74.9 | 84.0 | 120.9 | 103.0 | 2061 |
| `l_load11`: 11 / 11 / 11 / 7, patch 2,2,1,0 | 56.9 | 78.3 | 85.5 | 114.3 | 85.1 | 2323 |

- **The split solves it, the patch does not.** With 12 / 12 / 12 / 4, two drafts cost nothing measurable at 4 streams (106.3
  against 107.2 without drafts) and keep most of the gain for two long conversations (+14% against no drafts on this split).
- **The patch made 4 streams slower** (96.9, and 85.1 on the other split). The likely reason: at 0 drafts the draft layer still
  follows every token, so the last card pays for drafting and gets no drafts. The last card was the busiest (70% and 78%).
  The patch was taken out of the engine again.
- **0.1.78 is not measurably faster or slower than 0.1.77** here: within 3% at one and two requests, inside the noise at 3 and 4.
- **12 / 12 / 12 / 4 reads long prompts about 12% slower** than 11 / 11 / 11 / 7.
- Short streams vary by up to 10% between starts, so the differences at 2 and 3 short streams are not proven. At 2 short streams
  drafts gave nothing.

Recommended: `layer_split` 12,24,36, `STRATA_PIPED_MTP=2`, `--batch-mtp`, without the bit-plane head (see the top). No new engine is needed.

## Round 8: the output heads on all four cards (2026-12-12)

6 settings, two rounds, no failures. `STRATA_HEAD_SPLIT` ran on GPUs for the first time. All requests use temperature 0.7, top-p 0.9 and
repetition penalty 1.05 with a fixed seed. No bit-plane head anywhere. All on 12 / 12 / 12 / 4 with 2 drafts per slot, except `h_nodraft`.
`base` is engine 0.1.77, the others 0.1.78. Tok/s, median of 2.

| setting | one short | one long | two short | two long | 4 short |
|---|---|---|---|---|---|
| `base` | 49.8 | 51.2 | 75.9 | 71.7 | 95.8 |
| `h_ref`: new engine, nothing divided | 49.8 | 50.9 | 78.7 | 72.5 | 91.7 |
| `h_main`: main head | 53.5 | 55.2 | 79.8 | 75.1 | 99.5 |
| `h_draft`: draft head | 52.7 | 54.4 | 75.9 | 74.8 | 101.1 |
| **`h_all`: both** | **56.9** | **57.5** | **86.1** | **76.1** | **98.1** |
| `h_nodraft`: both, no drafts with several requests | 56.8 | 57.3 | 87.3 | 62.1 | 96.8 |

- **Both heads divided: one request +14% short and +12% long** (+14.7%, +10.3% by round), two long conversations +6% (+3.5%, +9.0%).
  At 4 streams +2%, inside the noise.
- **Same scores.** The start check found every bit equal in all runs, and the one-request short answers equal `base` (6 of 6). Long and
  4-stream answers differ from run to run, also between the two `base` runs. No answer repeated itself without end.
- **The heads alone, for one token:** main 3.74 -> 1.07 ms, draft 1.6-1.8 -> 0.47 ms. Above a perfect quarter that is about 0.13 and
  0.05 ms for the exchange.
- **Drafts for two long conversations still pay with sampling:** 76.1 against 62.1 without.
- It takes about 170 MiB more on each of the first three cards.

Recommended after round 8: `h_all`. Round 9 replaces it.

### What dividing the layers could add (estimates, nothing built)

From round 6's profile and a window of about 38 ms, with 43 to 85 us per exchange and the uneven experts counted:

| divided as well | saved per window | one request |
|---|---|---|
| experts only, 1 exchange per layer | 2 to 4 ms | x1.06 to x1.13 |
| experts, shared expert, q8 + qkv products, output projections, 2 exchanges per layer | 6 to 9 ms | x1.18 to x1.32 |

### Correction: what the layers' matrices can add (2026-12-12)

The x1.18 to x1.32 above counted small matrices as if a quarter of their time were saved whatever the exchange costs. Per layer, from
round 6's profile at about 3 tokens per window:

| part | per layer now | divided (estimate) |
|---|---|---|
| q/k/v and gate products of the 30 GDN layers | 0.26 ms | about 0.11 ms |
| output product | 0.08 ms | about 0.05 ms |
| shared expert | 0.06 ms | no gain, not built |

The heads of round 8 give the exchange: 10 to 20 us plus the data at 6.5 GB/s. Together about 5 ms of a 38 ms window: x1.1 to x1.15 for
one request. Built as `STRATA_DENSE_SPLIT` (`dense-split.patch`), not run on a GPU yet. Round 9 measures it.

## Round 9: the layers' large matrices on all four cards (2026-12-12)

5 settings and a profile run, two rounds, no failures, sampled requests as in round 8. Tok/s, median of 2.

| setting | one short | one long | two short | two long | 4 short |
|---|---|---|---|---|---|
| `base`: the live config of that day | 49.8 | 51.6 | 76.6 | 57.1 | 98.7 |
| `d_ref`: both heads | 56.8 | 57.7 | 85.8 | 74.6 | 98.7 |
| `d_in`: heads, the mixers' input matrices | 61.5 | 61.8 | 67.5 | 55.8 | 61.8 |
| `d_all`: these and the output matrices | 61.8 | 62.5 | 62.6 | 55.4 | 57.9 |
| **`d_solo`: as `d_all`, only while one request runs** | **61.5** | **62.2** | **85.8** | **76.1** | **102.5** |

- **One request gains about 8%** over the heads alone (+8% short, +8% long), 23% and 21% over `base`. Below the estimate of x1.1 to x1.15:
  a window got 2.7 to 3 ms shorter, not 5 ms.
- **Several requests lose 21% to 41% when their windows are divided too.** With `STRATA_DENSE_SPLIT_BATCH=0` they lose nothing.
- **`base` ran without drafts for several requests** (no `--batch-mtp` line in its log). In round 8 it had them, and two long
  conversations gave 71.7 instead of 57.1.
- **Same scores:** every matrix passed the bit check on every card. The one-request short answers equal `base` (6 of 6). No endless repeats.
- Start check, one GDN layer's input matrices, 3 tokens: about 180 -> 90 us. Copying rows back beats writing them directly, except for
  small blocks. The engine picks per size.
- Memory: the most loaded card reached 11.8 GB of 15 (`d_solo`).

Experts, from `d_prof`: about 10.5 ms of a 32 ms window (2.6 tokens), the largest part left. Estimate if divided: 3 to 4.6 ms less,
x1.09 to x1.15 for one request only. Each card would also hold a quarter of the other cards' experts, about 2 GiB.

Recommended now: `d_solo` (`split_on.py`).

## Round 10: run on the server by Qwen4 (2026-12-13), reviewed here

Qwen4 built an engine on the server (commit `b161ba76c`, deployed as `engine-0.1.78-a16-opt`): the tensor split of rounds 8 and 9, plus
a gate/up kernel with 512 threads for IQ3 (`STRATA_GU_NT512=1`) and an unused switch for the down projection. It then tested four more
switches that the engine already had. Two rounds, sampled requests, same prompts as round 9.

**Half of the run cannot be used.** Until about 11:20 another client was reading a long prompt: in six of the eight first-round runs one
prompt ran at 9 to 11 tok/s. `base` in the first round is among them, so the "text equal to base" column and the medians of the run's own
summary are not reliable. The numbers below are from the clean runs only (round 2, and both rounds of `o_nt` and `o_all`).

**The headline (60.2 -> 65.5 tok/s for one request) is mostly a first-request effect.** The first measured request after each start
carries about half a second of first-use work in some starts and not in others (106 windows at 37.8 ms against 32.6 to 33.2 ms with the
same text). The `code` prompt therefore reads either about 64 or about 73 tok/s, whatever the setting.

Tok/s, clean runs:

| setting | short prose / facts | long: edit / log / tests | two long | 2 short | 4 short |
|---|---|---|---|---|---|
| `base`: engine 0.1.77, no split | 43.8 / 49.8 | 54.0 / 43.1 / 54.2 | 59.6 | 79.1 | 97.2 |
| `o_ref`: new engine, nothing divided | 43.7 / 49.8 | 54.8 / 43.1 / 56.0 | 63.6 | 78.6 | 97.5 |
| `o_solo`: heads and matrices on 4 cards (round 9's `d_solo`) | 55.1 / 61.7 | 66.5 / 56.5 / 65.3 | 70.4 | 82.5 | 104.6 |
| `o_nt`: + `STRATA_GU_NT512=1` | 55.1 / 61.5 | 66.1 / 56.1 / 64.9 | 70.8 to 72.8 | 82.4 to 87.7 | 98.6 to 104.9 |
| `o_lk`: + `STRATA_PIPED_LOOKUP=1` | 55.4 / 61.9 | 66.0 / 56.4 / 65.6 | 71.4 | 87.6 | 102.8 |
| `o_topk`: + `STRATA_TOPK_SPLIT=1` | 55.2 / 61.8 | 66.8 / 56.8 / 65.6 | 71.7 | 87.1 | 107.8 |
| `o_attn`: + `STRATA_QSA_SPLIT_ATTN=1` | 58.2 / 64.2 | 67.8 / 56.1 / 70.8 | 77.3 | 76.5 | 92.5 |
| `o_all`: all four | 57.8 / 63.8 | 66.4 / 59.6 / 68.5 | 74.5 to 75.2 | 82.1 to 89.0 | 96.3 to 97.8 |

- **Split attention is the one that helps one request:** a window of a long conversation gets about 1.4 ms shorter (draft -0.9 ms, verify
  -0.4 to -0.6 ms), 3.5 to 4%. Two long conversations gain 6 to 10%. Four short requests lose 7 to 10%.
- **Split attention is also the only one that changes the text.** Every other setting gave exactly the text of `base` in the clean runs.
  With split attention the text is different but the same in every run: a difference in rounding. No answer repeated itself without end.
  (Corrected after round 14: this holds for the short answers. The long answers differ from run to run in this data too, see there.)
- **The new gate/up kernel is correct and gains nothing here:** same text, a window about 0.5% longer.
- **Split top-k:** exact, about 0.5% faster on one long request.
- **Lookup drafts for several requests:** exact. In the two-long test 305 of 334 lookup drafts were kept, with no net gain there. It can
  pay when two requests copy much text from their context.
- The kernel change also makes IQ3 packs on RTX 40 and 50 cards take the 512-thread kernel, where that switch is on by default. That is a
  default change on cards nobody measured, so it is fine for this server's build and not for a pull request as it is.

Recommended after round 10 (round 14 replaces it): `o_all` without `STRATA_GU_NT512`. `o_all` as it runs today is within 1% of that.

## Round 14: the experts on all four cards, and the commits at the same time (2026-12-13)

9 settings, two rounds (the profile one round), sampled requests as in rounds 8 to 10. `STRATA_MOE_SPLIT` and `STRATA_COMMIT_OVERLAP` ran on
GPUs for the first time. Every `m_` setting runs engine 0.1.79 (`engine-0.1.79-a16-moe`) on 12 / 12 / 12 / 4. `base` is the live config of
that day: another engine build (`engine-q4-latest`) with both heads, the matrices, split attention, lookup drafts and split top-k on. Its
short answers equal `m_fast`'s, token for token.

The first two starts of the run ended in `base` itself: the server answered "draining", and podman could not restart the container
("paused or unknown state"). Both times the run stopped itself after two failed starts. The third start, in a new container, ran without a
failure, and the cards were quiet before every test.

Tok/s, median of 2. The first prompt after a start is left out: in some starts it carries about 0.4 s of first-use work (74 or 86 tok/s
on the same windows).

| setting | short: prose / facts | long: edit / log / tests | two long | 2 short | 4 short |
|---|---|---|---|---|---|
| `base`: the live config | 57.8 / 63.8 | 63.5 / 59.7 / 67.3 | 70.1 | 81.5 | 92.2 |
| `m_ref`: heads and matrices on 4 cards | 55.4 / 61.8 | 65.8 / 56.2 / 69.0 | 75.0 | 85.0 | 103.2 |
| `m_moe`: and the experts | 61.8 / 70.8 | 76.5 / 62.5 / 74.9 | 76.3 | 90.4 | 108.0 |
| `m_moe5`: the same, 5 spare results a card | 60.2 / 69.0 | 74.2 / 61.5 / 75.3 | 75.9 | 89.1 | 114.3 |
| `m_commit`: `m_ref` and the commits at the same time | 56.3 / 63.0 | 68.2 / 56.5 / 67.9 | 76.5 | 84.6 | 105.9 |
| `m_all`: experts and commits | 62.8 / 72.3 | 73.0 / 63.5 / 78.0 | 72.7 | 90.5 | 112.2 |
| `m_win`: `m_all`, the draft layer looks back 8192 tokens | 62.8 / 72.2 | 80.9 / 63.8 / 78.3 | 74.6 | 90.2 | 107.9 |
| **`m_fast`: `m_all` with split attention, lookup drafts, split top-k** | **66.2 / 74.6** | **73.7 / 65.7 / 80.3** | 73.3 | 94.7 | 100.2 |

- **The experts on 4 cards: one request +11% to +16%.** Short 55.4 / 61.8 -> 61.8 / 70.8, the first two follow-ups at 82,000 tokens
  65.8 -> 76.5 and 56.2 -> 62.5. The two rounds agree within 0.3% on the short prompts. On equal windows the check of a window got 2.8 to
  4.9 ms shorter: 24.5 -> 21.7 ms for windows of 2.1 tokens on average, 29.3 -> 24.9 for 2.9, 32.9 -> 28.0 at 82,000 tokens.
- **Same results, bit for bit.** The start check ran every expert of every layer both ways and found the rows identical, for all four
  groups of layers in all 10 starts. No group was refused and no window size was kept whole. The short answers equal `m_ref`'s in every run
  of every setting without split attention (6 of 6 each), and so does the first follow-up at 82,000 tokens (11 of 11 runs). No answer
  repeated itself without end.
- **Start times, us for one layer, by tokens in the window:** layers 0-11: 114 -> 89, 219 -> 130, 321 -> 163, 443 -> 197. Layers 12-23:
  127 -> 95, 247 -> 138, 353 -> 175, 489 -> 211. Layers 24-35: 135 -> 97, 261 -> 141, 380 -> 183, 531 -> 219. Layers 36-39:
  140 -> 104, 271 -> 157, 388 -> 191, 526 -> 241. A real window gains about 60% of what these add up to (4.3 of 6.8 ms at 2.9 tokens).
- **Memory, measured: 2.0 to 2.2 GiB more on each of the first three cards and 2.6 GiB on the last** (worked out before: 2.1 and 2.5).
  At the peak of the tests `nvidia-smi` showed 13,809 of 15,356 MiB on the fullest card with `m_all` (1.5 GiB free) and 14,039 with `m_fast`
  (1.3 GiB free). Without the experts' copies: 11,777 (`m_ref`) and 11,997 (the live config). The engine's own count of free memory is 0.1 to
  0.2 GiB lower. During the tests a card took 0.3 to 0.5 GiB more than after loading, most of it at the first test with several requests.
  Images and three or more long conversations at once were not tested.
- **2 spare results beat 5** for one request: 61.8 / 70.8 against 60.2 / 69.0, in both rounds. Fewer than 2 was not tested.
- **Several requests lose nothing.** Their windows are not divided. Two long 75.0 -> 76.3, 2 short 85.0 -> 90.4, 4 short 103.2 -> 108.0;
  the two rounds of one setting differ by up to 7% in these tests.
- **Commits at the same time: +1% to +2% for one request.** The commit step of a window went from 0.90 to 0.29 ms (0.63 -> 0.21 for
  windows of 2.1 tokens), the check stayed the same. Short 55.4 / 61.8 -> 56.3 / 63.0, the same in both rounds. Same short answers (6 of 6).
- **The draft layer looking back 8192 tokens is not worth it.** Its step at 82,000 tokens got 1.2 ms shorter (3.95 -> 2.77 ms), but two
  of the three follow-ups then kept fewer tokens per window (1.90 -> 1.81 and 2.55 -> 2.41). One follow-up gained 5%, two nothing, and
  the text changed. With split attention the step already takes 2.8 to 3.1 ms.
- **`m_fast` against the live config: one request +14% to +17% short, +10% to +19% long.** Both give the same short answers on the same
  windows, which then take 27.4 ms instead of 32.5 (the first prompt, in a start without the first-use work), 24.7 instead of 28.2, 25.8
  instead of 30.2. Two long
  70.1 -> 73.3, 2 short 81.5 -> 94.7, 4 short 92.2 -> 100.2.
- **The three other switches of `m_fast` gain 3% to 5% for one request and cost with four short requests:** 100.2 against 112.2. Round 10
  found that split attention is the one that costs there.
- While one request runs the cards are now busy 50 / 46 / 46 / 42% of the time (before: 38 / 38 / 38 / 28%). No card left 1755 MHz, and
  none took more than 54 W.

### Long answers differ from run to run, with every engine

The second and third follow-up of the long conversation gave `m_ref`'s text in 6 of the 9 runs that had a new switch on. In 3 runs they
gave another text. `m_ref` gave the same text in both of its rounds. This is not caused by the new switches:

- `m_moe` in round 1 and `m_commit` in round 2 gave the same other text, and they share no new switch. `m_all` in round 1 gave a third.
- The engines of round 10 have none of the new code and do the same. `o_nt`, clean in both rounds and with the same settings, gave two
  texts for the second follow-up. `base` and `o_ref` there differ in the third.
- `base` of this round gave different texts in its two rounds, from the first follow-up on.
- The windows change before the text does. The first follow-up gave the same text in all runs, in 140 or 141 windows in most of them and in
  130 and 132 in the two runs that later gave the same other text. So the number of drafts offered is not the same in every run.

Why the drafts differ from run to run is not known. It was not looked for in the code.

Recommended after round 14: `m_fast`, that is the live config with engine `engine-0.1.79-a16-moe`, `STRATA_MOE_SPLIT=1` and
`STRATA_COMMIT_OVERLAP=1`. `split_on.py on` writes it into the live config and keeps the old one; `split_on.py off` goes back. Watch the memory of the first three cards for the first days. Without `STRATA_MOE_SPLIT` the memory is as before.
