# Two-straggler IR (version 2)

Same format as [the single-straggler IR](../README.md), with two late GPUs instead of one.
Background and results: [TWO_STRAGGLERS.md](../../TWO_STRAGGLERS.md).

Generate with `python3 compiler/synth_k2.py <strategy> <n> ir/k2/n<n>_<strategy>.json`;
check with `python3 compiler/simulate_k2.py ir/k2/*.json` (add `--trace` to see every round).

```json
{
  "version": 2,
  "n": 4,
  "stragglers": [2, 3],
  "chunks": 2,
  "strategy": "interleaved",
  "source": "compiler/synth_k2.py interleaved 4 --tries 2000 (seed 0)",
  "rounds": [
    [
      {"src": 2, "dst": 0, "chunk": 0, "op": "add"},
      {"src": 3, "dst": 1, "chunk": 1, "op": "add"}
    ]
  ]
}
```

What changes from version 1:

- **Stragglers.** `"stragglers": [n-2, n-1]` replaces `"straggler": n-1`. They are always the last two
  ranks, listed in the order they are expected to arrive. Ranks `0..n-3` are on time.
- **Chunks.** Each buffer is split into `n - 2` chunks (`"chunks"`), not `n - 1`.
- **Starting state.** Before round 0, ranks `0..n-3` run a ReduceScatter among themselves, so rank `r`
  holds chunk `r` summed over the on-time GPUs. Neither straggler is in that sum.
- **One-way add.** A straggler may send its chunk to rank `r` without getting anything back:
  a single `add` op, where version 1 always has the pair of `add` ops of a StragglerMatching.
  Rank `r` then holds the on-time sum plus that one straggler.

Unchanged: `add` and `write` mean the same thing, `write` is only used for chunks that are fully summed
(all `n` GPUs), every op in a round reads the values from the start of the round, and each rank sends at
most once and receives at most once per round. `compiler/codegen.py --mp` accepts these files as they are,
with or without `--pipeline`; the caller passes `chunkSize = count / (n - 2)`.

## Files

| File | Rounds | Transfers |
|---|---|---|
| `n4_sequential.json` | 5 | 10 |
| `n4_interleaved.json` | 3 | 10 |
| `n8_sequential.json` | 14 | 54 |
| `n8_interleaved.json` | 9 | 54 |
| `n16_sequential.json` | 32 | 238 |
| `n16_interleaved.json` | 19 | 238 |

`sequential` folds in the first straggler, then the second. `interleaved` folds in both at the same time.
