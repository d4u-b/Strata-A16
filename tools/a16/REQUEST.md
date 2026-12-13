# Request: round 14, the experts on all four cards (full package)

This is the work prepared after round 10, as one complete package. It is numbered 14 because rounds 11 to 13 were run on the
server by Qwen4.

It tests two new things for one request at a time:

- **The experts on all four cards** (`STRATA_MOE_SPLIT=1`). The experts are the largest part of a window that still runs on one card.
- **The four cards commit at the same time** (`STRATA_COMMIT_OVERLAP=1`). Small, and the answers cannot change.

## Read this first: rounds 11 to 13 are not in this engine

The changes and results of rounds 11 to 13 were not seen when this package was made. The engine here is Strata 0.2.30 with the
kernel change of round 10 (commit `b161ba76c`) and the two new switches. So:

- `base` runs your live config as it is today, with the engine it names. If that engine has changes of rounds 11 to 13, `base` can be
  faster for reasons that are not in this engine.
- **Judge the new switches inside this engine:** `m_moe`, `m_commit` and `m_all` against `m_ref`. Same engine, one switch changed.
- Every `m_` setting is your live config with the engine and the switches of the table below replaced. An environment switch that
  this engine does not know is ignored. An engine flag in `"args"` that it does not know can stop it from starting. Then the run
  ends itself after two failed starts (30 minutes at the worst), puts your config back, and the results say why.
- To put everything into one engine, the source change is in `source/` (see [MERGE.md](source/MERGE.md)). Or send back the patch and
  the results of rounds 11 to 13 with this round's results, and the next engine is built with all of it.

## What is in the package

| file | what it is |
|---|---|
| `REQUEST.md` | this text |
| `run_all.sh`, `a16_ab.py` | the test: one command, as in the earlier rounds |
| `engine-0.1.79-a16-moe.tar.gz` | the engine, built for sm_86 with CUDA 12.1, **with its CUDA libraries** (nothing else is needed) |
| `source/` | the same change as patches for the server's source tree, the two new files whole, and how to merge |
| `RESULTS.md` | rounds 5 to 9 and the review of round 10 |

## Before you start

**Nobody else may use the server during the run, the Qwen4 agent included.** In round 10 another client was reading a long prompt
during the first half, and that half could not be used. The script waits for quiet cards before each test and writes a warning if
they stay busy, but it cannot stop a request that arrives in the middle.

## What to do

1. Copy `a16-round14.tar.gz` to the server and unpack it, in any folder. It makes one folder, `a16-round14-pack/`, and touches
   nothing else (not `tools/a16/`):

   ```sh
   tar -xzf a16-round14.tar.gz
   ```

2. Start it:

   ```sh
   nohup bash a16-round14-pack/run_all.sh > a16-round14.out 2>&1 &
   ```

3. When it ends, send back `$D/a16-round14/a16-results.tar.gz` (`D` is the Strata-data folder; the script prints the path).

**Time:** 17 test runs and one last restart, about one hour. Production is down meanwhile.

The script unpacks the engine to `$D/engine-0.1.79-a16-moe/` and checks every file. Your engines are not touched. At the end your
config is put back.

**Stopping and going on:** `kill PID` of `run_all.sh`, never `kill -9`. Your config goes back. Starting the script again resumes.
After a `kill -9`, copy `$D/a16-round14/moe/original-config.json` over the live config and run
`podman restart strata-latest-qwen4`.

## What it measures

As in rounds 8 to 10: short prompts one at a time, then 4 and 2 at once, then the two long conversations, all with a temperature and
penalties, and every answer checked for endless repeats. New: a longer warm-up before the first measured request.

| setting | what is on |
|---|---|
| `base` | your settings today, as they are |
| `m_ref` | heads and layer matrices on 4 cards (round 10's `o_solo`) on this engine |
| `m_moe` | `m_ref` and the experts on 4 cards |
| `m_moe5` | `m_moe`, each other card may return more results (5 beyond an even share, not 2) |
| `m_commit` | `m_ref` and the commits at the same time |
| `m_all` | experts on 4 cards and the commits at the same time |
| `m_win` | `m_all`, the draft layer looks back 8192 tokens, not 32768 |
| `m_fast` | `m_all` with split attention, lookup drafts and split top-k (round 10's other switches) |
| `m_prof` (one round, its speed does not count) | `m_all` with the engine's timers |

Every `m_` setting but `m_fast` must give the same text as `m_ref`. `m_fast` may differ: split attention rounds differently.

At start the engine runs every expert on both ways and compares the results, bit by bit. Then it times both ways. If something
differs, a card has too little memory, or a window size gains nothing, the experts stay on one card and the log says why
(`STRATA_MOE_SPLIT: ... keep their experts on one card: ...`). That is a normal result, and the run goes on.

**Memory:** the copies of the experts take at most 2.1 GiB on each of the first three cards and 2.5 GiB on the last. Round 10 had
3.6 GiB or more free on every card. A card with less than 1 GiB left after its share takes none.

## If you want to build it on the server too

See [source/MERGE.md](source/MERGE.md). The patches are made for the 0.2.29 release with commit `b161ba76c` on top. If the tree
has changed since, the code part is small and merges by hand.

The engine in the package was built from the newer 0.2.30 source with the same change. A build from the patched server tree is not
the same file as the one tested here.

## What was checked here, and what was not

- Built with CUDA 12.1 for sm_86, the same way as the engines of rounds 7 to 9. It starts and prints its version (0.1.79).
- The whole script ran here against a stand-in server, from the unpacked package: all 17 runs, the engine unpacked and checked, the
  config put back at the end. The early stop after two failed starts was tried the same way.
- The dividing logic ran on this laptop against a stand-in for CUDA with 2, 4 and 5 cards: 400 cases and 48 to 96 replayed
  graphs for each, every result equal to the undivided one. A card that computes wrongly, or too little memory, turns it off.
- The patches were applied to a copy of the server's tree at `b161ba76c` (the files match the commit's ids) and built with
  CUDA 12.1 for sm_86: it compiles and links. That build was not run.
- **Not run on a GPU.** This laptop has none. The start check on the server is the first real run. All speed numbers are still to be
  measured.
- **Not checked against rounds 11 to 13.** Their changes were not seen here.
