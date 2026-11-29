> This document is a point-in-time snapshot (measurements of 2026-11-28, one RTX 3080 Ti, Node + Dawn / Vulkan, the
> registered `nvidia-ampere` table with its grid-fill rule) of the split-K linear's last two measurements: its kernel
> ratios re-measured on the grid-fill rule's tiles, and the end-to-end Session A/B that is perf-ledger K-115's kill
> line. It is not a design source of truth: the split-K linear was deleted from the repository after this A/B
> (perf-ledger K-115); its code — the kernel and the selection rule E below — is kept at the annotated tag
> `archive/split-k-rule-e`. The scripts and records are under `outputs/misc/splitk-on-grid-2026-11-28/` (`bench.ts`,
> `analyze.ts`, `fit3.ts`, `rows.json`) and `outputs/misc/splitk-session-ab-2026-11-28/` (`splitk.ts`,
> `summarize.ts`, `results.json` and one record per target), local and untracked; the numbers below are their output
> (the medians of section 3 recomputed from `rows.json`).

# The split-K linear: rule E on the grid-fill tiles, and its Session A/B

## 1. What was asked

K-115 filed a selection of the split-K GEMM by level, with a kill line: if the Session A/B of `@karume/runtime/tune`
on Gemma 4 E2B / E4B prefill at `i4-fast` and `bf16-fast` (P = 1K and 4K, a 5 % minimum gain) adopts on no measured
device, the split-K linear is deleted. Its kernel ratios ([research 2026-11-28](2026-11-28-splitk-gemm-skeleton.md))
were measured against the reference GEMM on the row-count tile, before the grid-fill rule (perf-ledger K-116) gave
under-filled grids a smaller tile. Two questions came first: does the split still gain on the tiles the rule now
picks, and what rule selects where it does. Then the kill line was run with that rule.

## 2. Reading

- **On the grid-fill tiles the split still gains on most shapes, and never where the tile is 128 × 128.** Of 249
  shapes (243 Gemma 4 linears of the `reorder` presets — E2B / E4B `bf16-fast`, E2B / E4B / 12B / 26B `i4-fast` — at
  4 to 768 rows, bf16 and i4, and 6 f32 shapes of vision families as a control), 233 have a slice count the kernel allows (16 have K too short for two slices of 256
  terms). 222 of those are selectable (K ≤ 10,240, the K ceiling the A/B band at large K called for); 146 of the 222
  still gain (the best slice count faster than the reference by at least 1.065 × the run-to-run spread). None of the
  13 selectable shapes whose grid-fill tile is the ladder's largest, 128 × 128, gains (best ratios 0.961 to 1.059).
- **Rule E selects without a loss on these shapes.** Split only when the grid-fill rule's tile is not the ladder's
  largest and the reference grid has at most 73,728 threads; the slice count is the smaller of 4 and the largest count
  that keeps at least 256 terms per slice. It picks 165 of the 222: 141 wins, 24 neutral, 0 losses (no pick slower than
  the reference by more than its spread; the slowest is bf16 256 × 2560 × 2048 at 4 slices, 1.004 against a spread of
  1.026). It misses 2 winners (i4 and bf16 128 × 10752 × 2560, 86,016 threads). With a cap of 8 instead of 4 it wins 143
  but one pick loses by the strict count.
- **End to end the split does not reach the kill line.** On the eight kill-line targets the Session A/B adopts on none:
  2 reject (faster, but by less than 5 %) and 6 are inconclusive; the median split / base ratio lies between 0.973 and
  1.042. The kernel gain is real but small against a prefill: at P = 1K about half of the linear GEMM dispatches take
  the split (530 of 1,104 on E2B, 612 of 1,372 on E4B), and the prefill's median moves by −2.7 % to +4.2 %.
- **Outside the kill line, short prompts gain.** E4B `bf16-fast` at P = 64 adopts (0.796: 602 of its 686 linear GEMM
  dispatches split); E2B `bf16-fast` at P = 64 has a median of 0.855 to 0.875 over two passes but stays inconclusive
  (its noise floor is about a quarter of its prefill). At `i4-fast` and P = 64 no linear takes the split; at P = 256
  every target is inconclusive (0.941 to 1.006).
- **Outputs.** In every pass of every target the first token and a 32-token greedy continuation are the same with and
  without the split.

## 3. The kernel ratios on the grid-fill tiles

`bench.ts` times the split partial and the combine against the reference linear GEMM on the tile
`gemmShapeGeometry` gives each shape under `nvidia-ampere`, interleaved, by GPU timestamps: repetitions calibrated to
about 6 ms on the reference arm, one round = every arm in a shuffled order and then in the reverse, a round's ratio =
the arm's mean over the reference's, 7 rounds per run, the run's ratio the median. Three runs; runs 2 (reverse order)
and 3 (forward) are the clean pair (their geometric mean is the ratio, their max / min the spread — median 1.011,
largest 1.107 for the best arms of the 222 selectable shapes), run 1 is kept with its slow-state arms flagged. A shape
gains when the best slice count's ratio beats the reference by at least 1.065 × its spread. The median of a set of
even size is the midpoint of its two middle values.

| Tile of the grid-fill rule | Selectable shapes | Gain |
| --- | --- | --- |
| 128 × 128 | 13 | 0 |
| 64 × 64 | 144 | 89 |
| 64 × 32 | 17 | 17 |
| 32 × 32 | 25 | 23 |
| 16 × 16 | 23 | 17 |
| All | 222 | 146 |

Over the 146 that gain, the best ratio runs from 0.233 to 0.915 (median 0.642). The six f32 control shapes, all on the
64 × 64 tile: SigLIP2 base mlp.fc2 0.438 and Lucida 1024 fc2 (deep) 0.556 at 8 slices, Lucida 1024 fc2 (stage) 0.807,
SigLIP2 so400m mlp.fc2 0.883 and Depth Anything mlp.fc2 0.875 at 4 slices (all gain), SigLIP2 so400m attention 0.952
(neutral).

Rule E's 165 picks have ratios from 0.305 to 1.004 (median 0.702). `fit3.ts` compares it with design A (the
largest slice count whose split grid stays at or under a thread target): at the target that fits the strict count
(61,440 threads) design A picks 100 shapes, all wins, and misses 46 winners; at the one that fits the margin count
(131,072) it picks 157, 133 wins, one loss by the strict count. Raising rule E's bound to 86,016 threads would pick 169
and miss no winner, with its slowest pick at 1.020 (spread 1.038).

## 4. The Session A/B

`splitk.ts` runs `runSessionAb` and `judgeSessionAb` of `@karume/runtime/tune` on the experiment branch that carried
rule E (the tag's commit): arm `base` is the preset as distributed, arm `split` the same with the private key
`LINEAR_SPLIT_K`; both acquire the adapter's registered profile (`nvidia-ampere`, which carries the grid-fill rule).
Every visit acquires its own device and pipeline; a run is the prefill of a fixed prompt of P tokens and the first
sampled token, the second run of a visit is timed; 7 rounds; a 5 % minimum gain. A probe visit per arm before the A/B
reads the executed pipeline keys and a 32-token greedy continuation. The driver waits for an idle GPU and a cool-down
before each target and re-runs a target once when a run took over 1.5 × its arm's median (both passes kept).

| Model | Preset | P | Kill line | Pass | Base median / min (ms) | Split median / min (ms) | Split ÷ base (median) | Verdict | Split partials (linear GEMM dispatches base → split) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2B | `bf16-fast` | 1,024 | yes | 1 | 513.2 / 505.5 | 499.6 / 496.5 | 0.973 | reject | 530 (1104 → 574) |
| E2B | `bf16-fast` | 4,096 | yes | 1 | 2103.7 / 1998.2 | 2068.1 / 2011.5 | 0.983 | inconclusive | 1450 (3312 → 1862) |
| E2B | `bf16-fast` | 4,096 | yes | re-run | 2091.7 / 2036.2 | 2062.6 / 2016.9 | 0.986 | inconclusive | 1450 (3312 → 1862) |
| E4B | `bf16-fast` | 1,024 | yes | 1 | 924.5 / 896.1 | 963.7 / 890.3 | 1.042 | inconclusive | 612 (1372 → 760) |
| E4B | `bf16-fast` | 4,096 | yes | 1 | 3672.7 / 3638.8 | 3641.7 / 3573.4 | 0.992 | inconclusive | 1332 (4116 → 2784) |
| E4B | `bf16-fast` | 4,096 | yes | re-run | 3705.4 / 3648.2 | 3659.6 / 3499.3 | 0.988 | inconclusive | 1332 (4116 → 2784) |
| E2B | `i4-fast` | 1,024 | yes | 1 | 505.9 / 504.5 | 497.2 / 494.2 | 0.983 | reject | 530 (1104 → 574) |
| E2B | `i4-fast` | 4,096 | yes | 1 | 2039.2 / 2025.2 | 2014.5 / 1995.8 | 0.988 | inconclusive | 1450 (3312 → 1862) |
| E4B | `i4-fast` | 1,024 | yes | 1 | 903.7 / 894.5 | 893.4 / 877.9 | 0.989 | inconclusive | 612 (1372 → 760) |
| E4B | `i4-fast` | 4,096 | yes | 1 | 3684.1 / 3542.5 | 3667.4 / 3590.0 | 0.995 | inconclusive | 1332 (4116 → 2784) |
| E2B | `bf16-fast` | 64 | no | 1 | 89.3 / 87.6 | 78.2 / 75.9 | 0.875 | inconclusive | 442 (552 → 110) |
| E2B | `bf16-fast` | 64 | no | re-run | 90.1 / 88.2 | 77.0 / 74.3 | 0.855 | inconclusive | 442 (552 → 110) |
| E2B | `bf16-fast` | 256 | no | 1 | 163.5 / 154.3 | 156.9 / 153.5 | 0.960 | inconclusive | 300 (552 → 252) |
| E4B | `bf16-fast` | 64 | no | 1 | 131.5 / 129.4 | 104.6 / 101.6 | 0.796 | adopt | 602 (686 → 84) |
| E4B | `bf16-fast` | 256 | no | 1 | 260.2 / 254.3 | 255.7 / 252.2 | 0.983 | inconclusive | 432 (686 → 254) |
| E2B | `i4-fast` | 64 | no | 1 | 74.0 / 72.5 | 73.6 / 72.4 | 0.994 | inconclusive | 0 (0 → 0) |
| E2B | `i4-fast` | 256 | no | 1 | 165.8 / 153.8 | 156.1 / 147.5 | 0.941 | inconclusive | 300 (552 → 252) |
| E4B | `i4-fast` | 64 | no | 1 | 128.5 / 121.3 | 127.4 / 118.6 | 0.991 | inconclusive | 0 (0 → 0) |
| E4B | `i4-fast` | 256 | no | 1 | 250.3 / 244.1 | 251.7 / 245.4 | 1.006 | inconclusive | 432 (686 → 254) |

The two rejects are consistent faster runs below the line (E2B `bf16-fast` −11.8 ms of 512 ms, E2B `i4-fast` −7.1 ms of
506 ms, both intervals of the median below zero). The inconclusive kill-line targets have a median difference inside
the noise floor, or (E2B `i4-fast` at P = 4K) an interval of the median that holds zero; their noise floors are 13 to
1,073 ms and their median differences −201 to +8 ms.

## 5. What a rebuild would have to settle

- **The memory estimate has no adapter.** It resolves the linear strategy with the default profile, which carries no
  grid-fill rule, so under rule E it splits nothing and counts no partial sums, while a Session on an adapter whose
  table carries the rule allocates them. Before the rule, the same no-adapter estimate overcounted instead (a shape
  only an adapter's table gives a parallel GEMV row took the split in the estimate).
- **The Session tests depended on the adapter's table.** Under rule E a Session splits only on an adapter whose
  registered table carries a grid-fill rule, so the GPU tests that build a Session under the key (the strategy's
  Session cases, the estimate's comparison with a Session's slot table) take the split only on such an adapter; the
  estimate's split-K case was red on the development machine's gridded table.

Conditions under which the candidate is worth filing again are in perf-ledger K-115.
