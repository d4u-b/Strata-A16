# The source change: experts on all cards, commits at the same time

Two switches, both off by default. With neither set, the engine does what it did before.

- `STRATA_MOE_SPLIT=1`: every card of a layer split computes a share of each layer's routed experts.
  `STRATA_MOE_SPLIT_BATCH=1` also divides the windows of several requests. `STRATA_MOE_SPLIT_SPARE=n` (default 2) is how many
  results each other card may return beyond an even share.
- `STRATA_COMMIT_OVERLAP=1`: the stages of a layer split start their commit graphs one after another and are waited for
  together.

The name is `STRATA_MOE_SPLIT` because `STRATA_EXPERT_SPLIT` is taken (the Intel SYCL engine).

## The files

| file | what it is |
|---|---|
| `a16-moe-code.patch` | the engine change alone: 3 changed files, 2 new ones |
| `a16-moe-docs.patch` | `docs/MULTI_GPU.md`, `docs/SETTINGS.md`, `terminal/data/settings-register.json` |
| `a16-moe.patch` | both in one |
| `engine/include/strata/core/expert_split.hpp`, `engine/src/core/expert_split.cu` | the two new files, whole |

The patches are made for the 0.2.29 release with commit `b161ba76c` on top (the tree of round 10). They need the head and matrix
splits of that commit (`head_split.hpp`, `dense_split.cu`).

## A tree that is still at `b161ba76c`

```sh
cd /path/to/the/source/tree      # the folder with engine/ and docs/
git apply --check /path/to/source/a16-moe.patch && git apply /path/to/source/a16-moe.patch
```

## A tree that has changed since (rounds 11 to 13)

Try the code part with a three-way merge. The docs part is the likely one to conflict (it adds rows to sorted tables), and the
engine does not need it.

```sh
git apply --3way /path/to/source/a16-moe-code.patch
```

If that does not go through, the change is small enough to do by hand:

1. Copy the two new files into `engine/include/strata/core/` and `engine/src/core/`.
2. `engine/cmake/strata_gpu_engine.cmake`: add `src/core/expert_split.cu` to the sources of `strata_engine`, after
   `src/core/dense_split.cu`.
3. `engine/include/strata/core/verify.hpp`: include `strata/core/expert_split.hpp`, and add the member
   `std::unique_ptr<ExpertSplit> expert_split_;` under `#if defined(STRATA_HAVE_EXPERT_SPLIT)`, beside `dense_split_`.
4. `engine/src/core/verify.cpp`, seven places (read them in `a16-moe-code.patch`):
   - `Verifier::init`, after the block that sets `all_resident_`: build the list of this stage's layers and call
     `ExpertSplit::make`.
   - `Verifier::record_window`, in `post()`: the flag `xs_ok`, and in the `ar_on()` branch the call
     `expert_split_->record(...)` in place of the `grouped(...)` launch when `expert_split_->takes(l, n)`.
   - Before `Verifier::set_commit_async`: the function `commit_overlap()`.
   - `Verifier::commit`, three places: the flag `overlapped`, the branch that starts the graph without waiting, and the wait
     after `next_->commit(...)` at the end.

## How it was built here

```sh
cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_EXPERIMENTAL_SM60=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON \
    -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_GEOMETRY=q4_lite '-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual'
cmake --build build --target strata
```

CUDA 12.1. Only the CUDA build was made. HIP, SYCL and Metal were not built.

## What to look for in the engine log

One line per stage at start. Either the times of one layer both ways, by tokens in the window:

```
strata: STRATA_MOE_SPLIT: layers 12-23 (CUDA1): the experts of 12 layers on 4 cards, rows identical, up to N MiB on each other card; us a layer by tokens 1: a -> b, 2: ...
```

or the reason it stays off:

```
strata: STRATA_MOE_SPLIT: layers 12-23 (CUDA1) keep their experts on one card: ...
```

A token count marked `(kept whole)` gained less than 3% and stays on one card.

## What is known and what is not

- The dividing logic was run against a stand-in for CUDA on a machine with no NVIDIA card: every result equal to the
  undivided one. **It has not run on a GPU.** No speed is measured.
- It needs every expert of the stage in VRAM (the "zero-doorbell graph" line), a native pack, and cards that can reach each
  other's memory. It refuses Q4S packs, nibble layers and Hadamard-folded experts.
- Memory: each other card holds its share of every layer it does not run. A card with less than 1 GiB left after its copies
  takes none, and that stage stays as it was.
