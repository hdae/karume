> A point-in-time investigation record (2026-12-03 to 2026-12-05): why the draft-parity check of Gemma 4 26B A4B's QAT
> MTP drafter stays under its 99% floor, and why 12B misses two drafts with f16 full states. Every number below was
> read from workbench records under `outputs/workbench/` and from torch runs on the CPU; the scripts, the torch dumps
> and their logs are under `outputs/misc/drafter-margins-26b/` (outside git, with a `README.txt` that gives the
> commands). Nothing here is a design source of truth or a decision
> ([spec/workbench.md](../spec/workbench.md#the-gemma-4-draft-paritys-record) says what the check does), and it is not
> edited to follow later events.

# Where the draft misses of Gemma 4 26B and 12B come from (2026-12-05)

The draft-parity check teacher-forces the target along a torch golden (200 cycles per case, three cases) and compares
the drafter's three drafts per cycle with the torch drafter's. 26B A4B matched 1779 of 1800 with f16 full states and
1780 with f32 (Chrome on an RTX 5070 Ti), under the floor of 99%; 12B matched 1798 of 1800 with f16 full states on both
machines. The question was whether a kernel, the drafter, a backend or the reference is wrong.

## Result

Nothing in the port is wrong.

- **12B**: the two misses come from storing the full-attention states in f16. With f32 states `readme-recipes` matches
  600 of 600 on both machines.
- **26B**: the misses come from expert routing at near ties. Where torch's eighth and ninth router probabilities are
  closer than the noise of an f32 sum, the runtime picks the other expert; every later row attends to that row, the
  target's K/V leave torch's, and drafts whose two best candidates are close swap.

## The steps

Each step removed one candidate. "Relative error" is the relative L2 error of a row of a state slot against torch's.

| Step | What was done | What it showed |
| --- | --- | --- |
| 1 | The check records every mismatch (cycle, step, both ids) | 26B's 21 misses fall in 12 cycles; within a cycle every step after the first miss misses too |
| 2 | The goldens' procedure re-run in torch with the head's logits kept | At all 12 first misses the runtime's token is torch's second choice, the two logits 0.013 to 1.036 apart |
| 3 | The hidden handed to the drafter recorded (`recordHidden`) and fed to the torch drafter | Torch's drafts stay the goldens' (600 of 600 per case): the hidden moves no draft |
| 4 | The rows of the target's state slots the drafter reads recorded (`recordStates`) and fed to the torch drafter | With the runtime's K/V the torch drafter gives the runtime's drafts at every position (26B: all 21 misses; 12B: both); with torch's K/V it gives the goldens. The drafter's Session computes what torch's drafter computes |
| 5 | Torch run over the whole prompt with no cache, against the goldens' chunked, cached procedure | The two agree to float noise in every layer (12B and 26B), and the sliding-window rule is the runtime's. The runtime is the side that differs |
| 6 | 12B re-run with f32 full states | 600 of 600 on both machines; the medians of the K/V's error, per 256 rows, are 0.002% to 0.02% |
| 7 | 26B's per-layer K/V on the RTX 3080 Ti (the 12-layer cut, and the full model through the expert cache) against torch's | Every layer equals torch's to 0.0003% until a row whose eight experts are not torch's |
| 8 | Torch run with the runtime's expert picks imposed at every row and layer | Its K/V equal the runtime's: the median relative error of the last layer's K falls from 0.056% to 0.0005% |

## 12B: f16 full states

`readme-recipes`, T = 2441, the full-attention owner layer's K (`l47.k`), against torch with no cache.

| | f16 full states (RTX 3080 Ti) | f32 (RTX 3080 Ti) | f32 (RTX 5070 Ti) |
| --- | --- | --- | --- |
| Drafts matched | 598 of 600 | 600 of 600 | 600 of 600 |
| Median relative error (overall for f16, per 256 rows for f32) | 0.05% | 0.002% to 0.010% | 0.002% to 0.020% |
| Row 1503 (the largest) | 66% | 1.4% | 2.8% |
| Row 1870 | 56% | 0.018% | 0.032% |

Rounding to f16 moves a value by 0.02%. A few rows multiply that by thousands: they are the rows where torch's own two
procedures differ most (row 1503: 0.33% between them, against a median of 0.0003%). f16 full states are an option for
GPUs that cannot hold the f32 slots; the default is f32.

## 26B: expert routing at near ties

`readme-recipes`, T = 2709, 30 layers, 8 of 128 experts per row and layer.

- Against torch's router probabilities, the runtime's picks (Node on the RTX 3080 Ti) differ at 576 (row, layer)
  pairs. Two of them are not downstream of an earlier one:

  | Row | Layer | Torch's eighth probability minus its ninth | The runtime's pick |
  | --- | --- | --- | --- |
  | 974 | 10 | 7.3e-8 | the ninth |
  | 1854 | 7 | 2.8e-8 | the ninth |

- Before a swap every layer's K/V are within 0.0003% of torch's. At row 974 the K of layer 11 is 6.3% off, and the
  rows after it pick the difference up through attention: the median error of the last layer's K is 0.0003% to 0.0005%
  over rows 0 to 1023 and 0.044% to 0.7% after.
- The 12-layer cut gives the same K/V as the full model's first 12 layers, bit for bit, and the prefill's chunk length
  (8 to 768) changes no bit.
- The RTX 5070 Ti took the swap at row 974 and not the one at row 1854 (read from its K/V; its picks were not
  recorded).
- With the runtime's picks imposed on torch, four rows of the last layer's K stay above 0.1% (the largest 0.85%, row
  1876), each 2 to 6 times what torch's two procedures differ by at the same row — the sensitive rows of 12B again, not
  a second cause.
- With only the two swaps imposed, torch's picks still differ from the runtime's at 127 pairs, three of them new first
  swaps (gaps 4.1e-8 to 5.2e-7): the model has many near ties, and which ones fall depends on the noise of each
  implementation.

A step that one summary showed at row 1024 — the sliding window's width — was the edge of a 256-row bin: the onset is
row 974, and the window and the ring play no part.

## What was not measured

- The routing of `readme-exporter` and `short-en` (the K/V and the replay were measured on `readme-exporter`; the picks
  only on `readme-recipes`).
- The draft match with torch's picks imposed on the runtime: the runtime has no input for the picks.
- Whether torch's own two procedures swap an expert at the one row where they differ by 2% to 5% (row 2383, from
  layer 19).
- The RTX 5070 Ti's picks.
