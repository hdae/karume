# Backlog — the source of truth for wave order and work items

> This file alone is the source of truth for the project's **priorities, wave order and unfinished items**.
> Status vocabulary: `now` (current wave) / `next` (the next big wave) / `later` / `release` / `parked` (with a revival condition).
> Operating contract: ① completed items are **deleted** (git and the ADRs / research hold the history) ② measured values and design arguments are
> **not written** here — point to the source (ADR / research / ledger) ③ the source of truth for filing, adopting or rejecting performance candidates and for their kill criteria is
> [perf-ledger](perf-ledger.md); this file only refers to them as waves ④ the source of truth for by-design constraints is
> [limitations](limitations.md) — a constraint appears here only when a ruling turns it into work.

## now — after the 0.24.0 release (released 2026-11-25)

0.24.0 is out: the five JSR packages, two new distribution repositories — `karume-embeddinggemma-2` (the first of
the `embeddinggemma` family) and `karume-anima-2.9b` — published and pinned, the other pins unchanged, and the
published-smoke green on Node and on Deno (19 manifests and the sbv2 `fromPretrained`). What it shipped is the
CHANGELOG's `[0.24.0]`. The two uploads' fragmentation tables read no FAILED row, and every part of 64 MiB or more
is above 10 MiB per term (the lowest reads 33.1). The order of what comes next is the maintainer's; the item put
after this release is the `later` item "The model cards and notices across repositories".

- **What the first publication of EmbeddingGemma 2 left open** (filed 2026-11-25):
  - The browser runs, done on 2026-12-06 (Chrome on an RTX 5070 Ti): `anima-step-timing` and
    `embeddinggemma-preset-ab` with their cached default, twice — Anima's two default presets show no stalled step
    (median step 1.9 s and 1.2 s at 1024×1024), and `i8` against `bf16` at 512 token ids is inconclusive (30 ms
    each), each preset repeating its vector bit for bit. The Playground's EmbeddingGemma page over the cached route —
    `bf16`, three text rows at 768 dimensions, then eight rows (three texts, three images, two audios) at 128; every
    vector finite and of unit length, and the maintainer read the similarities as sound.
  - Licence ledgers, model cards and notices (profiled on 2026-11-25 — `outputs/misc/card-notice-review-2026-11-25/`;
    the ledgers checked on 2026-11-26 — `outputs/misc/ledger-check-2026-11-26/`; both untracked). The ledgers were
    brought up to date by the commits of 2026-11-26 (the Gemma 4 rows, the stale moss, gemma4_qat and deberta-against-sbv2
    lines, the in-place notice of `deberta/patch.py` and the Swin Transformer notice in the BiRefNet generator among
    them), and the corrected cards and notices were uploaded on 2026-11-26 on the maintainer's approval: the two
    BiRefNet repositories, the four Irodori repositories, `karume-sbv2-jvnv` and `karume-gemma4`. The package
    pins moved to these repositories' commits in 0.25.0. The generators now write an
    Irodori `NOTICE.md` per repository of the MIT line, with the rest of the wording that differed between families
    (uploaded on 2026-11-29 — the `later` item "The model cards and notices across repositories").
- **Regular Gemma 4 `bf16-fast`** (perf-ledger K-110; published with `karume-gemma4` on 2026-11-20): the sha256 rows
  `e2b/bf16-fast` and `e4b/bf16-fast` of an environment other than the RTX 3080 Ti's, which has them (written only on
  the maintainer's OK). E2B's speculative decode is in the first item of `later`.
- **Irodori**: v4.1-small-mf's `i8-a8` has its own self A/B check since 2026-11-30 (ADR
  [0150](decisions/0150-irodori-meanflow.md); the third subject of `packages/e2e/tests/e2e_irodori_ab_test.ts` —
  bands, key census and both fault injections, measured on the RTX 3080 Ti with Node + Dawn). The workbench's
  `irodori-preset-ab` of it passed on another backend on 2026-12-06 (Chrome on an RTX 5070 Ti, twice with the same
  numbers): relRMS 1.2714e-2 (`no-ref`) and 9.5729e-3 (`caption`), inside the e2e's ceilings of 2.6e-2 and 2.0e-2.
  v4-Large's Playground page (ADR [0151](decisions/0151-irodori-v4-large.md)) ran in the same browser on 2026-12-06
  over the cached route: `i8-a8` with a caption voice, twice with the same samples (one sha256), every `dit` linear
  on the integer route (485 dispatches, 0 other), 8.3 s of audio in 8.8 s, and the maintainer heard nothing wrong.

## next — Gemma 4, in the maintainer's order (2026-11-08)

The items go in this order. The candidates of the other families wait until Gemma 4 has been gone through (the
maintainer's ruling of 2026-11-06).

1. **26B A4B (MoE)** (maintainer 2026-11-08): every expert resident (ADR
   [0145](decisions/0145-gemma4-26b-moe-resident.md), released in 0.19.0) and the exact expert cache with its host tier,
   self-speculation and per-layer slots (ADR [0146](decisions/0146-exact-expert-cache.md) and its addenda, released in
   0.20.0) are built; the measurements are [research 2026-11-08](research/2026-11-08-gemma4-26b-moe-cache.md) and
   [research 2026-11-10](research/2026-11-10-gemma4-26b-fast.md), the grouped `expert_linear` is perf-ledger K-104. The
   cache is built even if slow (the maintainer's ruling of 2026-11-09: a model whose experts do not fit in VRAM becomes
   possible in principle). Left:
   - 26B's QAT MTP drafter (`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant`), which the recipe ships, with
     every expert resident only: the expert cache keeps refusing `speculative`, and the two together are not planned
     (the maintainer's ruling of 2026-11-27 — taken up later if needed). Run in Chrome on the RTX 5070 Ti from the
     local mirror (2026-11-30, the Playground's chat page, three turns, one run each): with the drafter 77 of 138 and
     142 of 273 drafted tokens were accepted in the two long turns, the tokens were the ones of the run without it,
     and under `i4-fast` the decode was 98.5 / 79.4 / 97.9 tokens per second against 88.4 / 75.8 / 94.6 without it
     (`i4` with the drafter: 80.7 / 67.6 / 73.5; `i4` without it was not run). These runs had the other applications of that machine stopped, the system's own
     VRAM use down to 1.0 GB: the card has 16 GB, past about 15 GB the driver spills into shared system memory and
     the decode slows down greatly, and `i4-fast` with the drafter takes an estimated 14 GB (the maintainer's
     observation, not a measurement of the runtime's). The maintainer's reading: about 20 GB of VRAM for practical
     use. Uploaded to `karume-gemma4-qat` on 2026-11-30 on the
     maintainer's approval (the three drafter parts, with the manifest and the card files). The local mirror
     `models/karume-gemma4-qat` holds `26b/drafter` since 2026-11-28, where the mirror e2e takes its manifest and
     drafter container (no GPU); this machine checks the drafter on the 12-layer cut
     (`e2e_gemma4_26b_cut_drafter_test.ts`), where no draft is accepted. The export's three drafter goldens are in the
     test-asset dataset since 2026-12-01 (`goldens/gemma4-26b-qat-drafter/`), read by the mirror e2e's draft parity
     (`e2e_gemma4_qat_mirror_test.ts` ⑤, opt-in upstream parity), which is held on the 12 GB RTX 3080 Ti with its
     reason stated. The same check is the workbench entry `gemma4-draft-parity` since 2026-12-03
     (`@karume/gemma4-drafter-check`, shared with that e2e case; its Node runs of 12B and E2B on the RTX 3080 Ti
     matched 1800 of 1800 drafts). 26B ran in Chrome on the RTX 5070 Ti on 2026-12-03 with f16 full states, the
     only form that fits its 16 GB (the f32 run was cancelled): 1779 of 1800 drafts, 98.83%, under the 99% floor,
     the same count in two runs (600 / 586 / 593 per case, the misses growing with the draft step: 2 / 5 / 7 and
     0 / 3 / 4), every distinct floor held. This is not the e2e's configuration, whose floor was set with f32
     states. With f16 states on the RTX 3080 Ti (Node), 12B matched 1798 of 1800 and E2B 1800 of 1800, so f16
     states alone move drafts, by less than 26B's 21. 12B with f16 states in Chrome on the RTX 5070 Ti matched the
     same 1798 of 1800, case for case (600 / 598 / 600), so the other backend (D3D12, the Blackwell table) moves
     no draft of 12B. 26B then ran there with f32 states, the e2e's configuration (2026-12-03, 288 s, at the edge
     of the card's memory): 1780 of 1800, 98.89%, under the floor as well (600 / 584 / 596; per step 98.5% / 97.0%
     / 96.5% on `readme-recipes`), so the gap is not the f16 states — it is 26B's own, and **open**: the first
     draft step already misses, which points at the hidden state the target hands over or at the drafter's first
     step rather than at drift between steps. Not separated: the paths only 26B runs (the experts' routing and the
     grouped `expert_linear`), the backend on those paths, and how the golden's target was run. The record holds
     counts only; the next step is the misses themselves (cycle, step, both tokens). The entry records them since
     2026-12-03 (`karume-gemma4-draft-parity/2`), and the f16 run repeated with it (the same 1779): the 21 misses
     fall in 12 cycles spread over the continuations (`readme-recipes` cycles 13, 87, 135, 138, 148, 150, 154,
     168; `readme-exporter` 5, 23, 48, 138), and in each of them every step after the first miss misses too (12
     first misses — 2 at the first step, 5 at the second, 5 at the third — and 9 that follow one). So a miss is
     one draft that leaves the torch drafter's and stays off it, not a region of the input going wrong. Whether
     each first miss is a near tie between two tokens is not known: the drafter's graph returns token ids, not
     logits. Measured in torch the same day (the goldens' own procedure re-run on the CPU with the head's logits
     kept; files in `outputs/misc/drafter-margins-26b/`, outside git): the re-run reproduces the three goldens
     exactly (no draft and no token differs), and at each of the 12 first misses the runtime's token is the torch
     drafter's second choice, the two logits 0.013 to 1.036 apart (logits near 23 to 40; each within the lowest
     4.5% of its case's 600 margins). Of the 1800 drafts, 93 have a margin of at most 1.036: the runtime matches 79
     of them, and no first miss lies above it. So the misses are swaps of two close candidates, not wrong drafts;
     what stays open is their size — a swap across a margin of 1.036 means the runtime's logits differ from
     torch's by that order at some drafts, which 12B (2 misses) does not show — and whether the floor of 99% fits
     26B is the maintainer's call. The 12-layer cut of 26B, whose layers run the experts, matches 1798 of 1800 of
     its own goldens on the RTX 3080 Ti (Node, 2026-12-04; 600 / 598 / 600), so the experts' paths over 12 layers
     on that backend do not make the gap; the full depth and the other backend are not separated. **The cause is
     the target's K/V the drafter reads, not the drafter** (2026-12-05). The entry records the hidden handed to the
     drafter (`recordHidden`) and the rows of the target's state slots the drafter reads (`recordStates`,
     `karume-gemma4-draft-parity/4`), and the torch drafter was re-run on the CPU with the runtime's values in
     place of its own (tools and logs in `outputs/misc/drafter-margins-26b/`): with the runtime's K/V it gives the
     runtime's drafts at every position — all 21 misses of 26B (`readme-recipes` and `readme-exporter`, Chrome on
     the RTX 5070 Ti, f16 full states) and both misses of 12B (`readme-recipes`, Node on the RTX 3080 Ti) — and
     with torch's K/V it gives the goldens, whichever hidden it is given. So the drafter's Session computes what
     torch's drafter computes, and the hidden moves no draft. What differs is the size of the K/V error against
     torch, per row as a relative L2: 12B's median is 0.07% to 0.2% and its 95th percentile 1% to 2%, with about
     fifteen prompt rows far off in all four slots (the worst 140%, cosine 0.017) and generated rows at most
     2.1%; 26B's median is 0.3% to 1.8%, its 95th percentile 6% to 14% and its largest 25% to 69%, generated rows
     included. The f16 storage accounts for 0.02%. **Open**: where in the target the K/V leave torch's — 12B's few
     far-off rows and 26B's broad error may or may not share a cause — and so whether it is a defect or the
     reach of a 4-bit target's rounding and of 26B's routing; the floor is not moved meanwhile. **Traced the same
     day, and neither is a defect of a kernel.** The reference holds: torch run over the whole prompt with no
     cache gives the K/V of the goldens' chunked, cached procedure to float noise (12B and 26B, every layer; the
     sliding rule is the runtime's), so the runtime is the side that differs. 12B's part is the f16 storage of
     the full states: with f32 states `readme-recipes` matches 600 of 600 on both machines (Node on the RTX 3080
     Ti, Chrome on the RTX 5070 Ti), the medians of its K/V's error per 256 rows are 0.002% to 0.02% of torch's, and the far-off rows shrink
     (row 1503 from 66% to 1.4% and 2.8%) — the same rows torch's own two procedures differ most at, so the
     0.02% rounding of f16 is amplified at a few sensitive rows. 26B's part is expert routing at near ties: with
     f32 states it matches 584 of 600 on `readme-recipes` (RTX 5070 Ti), and its K/V equal torch's to 0.0003%
     until a row where the runtime's eight experts are not torch's. Against torch's router probabilities over the
     prompt (2709 rows, 30 layers) the runtime's picks differ at 576 (row, layer) pairs, 2 of them not downstream
     of an earlier one: row 974 at layer 10 and row 1854 at layer 7, where torch's eighth and ninth experts are
     7.3e-8 and 2.8e-8 apart and the runtime took the ninth. Every later row attends to a row whose experts
     changed, so the error spreads and grows with depth (an apparent step at row 1024 was the bins' edge, not the
     window: the onset is row 974). The 12-layer cut and the full model give the same rows on the RTX 3080 Ti, the
     prefill's chunk length changes no bit, and the RTX 5070 Ti took the first swap and not the second. So 26B's
     draft misses follow from swaps of experts no f32 implementation can pin, not from the port; **open** is how
     26B's draft parity is to be judged then — the floor as it stands measures the routing's ties with the
     drafter — which is the maintainer's call. **Ruled 2026-12-05**: the match rate of a target that routes experts is recorded
     as a measurement and not judged (the distinct floor still is; `karume-gemma4-draft-parity/5`), the floor of 99%
     stays for every other target, and the standing check of 26B's drafter is the 12-layer cut; the investigation
     is in [research 2026-12-05](research/2026-12-05-gemma4-26b-draft-parity-cause.md). Not measured: the routing on `readme-exporter`, and the parity
     with torch's routing imposed.
   - 26B's vision: in the `later` item "Vision on E2B / E4B" (the maintainer's ruling of 2026-11-27);
   - the grouped `expert_linear` in a chat's decode in Chrome on the RTX 5070 Ti (its `kernel-check` identity passed
     there on 2026-11-19);
   - a depth sweep of self-speculation in Chrome (the Node sweep is research 2026-11-10 §7);
   - drafts chained on the GPU;
   - the load after a cut for its last row alone;
   - paying a miss as a transfer rather than a re-run (the PoC of
     [research 2026-08-31](research/2026-08-31-freetoken-moe-over-arraybuffer.md) paid it with one fence; the `later`
     item "MoE page-fault").

## later

- **After the 0.23.0 release (filed together on 2026-11-19; the order among them is not ruled)**:
  - Put after the release by the maintainer's rulings of 2026-11-19: the bf16 shapes
    that could take a parallel row of the default profile — in item 6 of "The move to maintained specs (ADR 0152)" below.
  - Here without a ruling on their timing: the two items below.
  - **E2B's speculative decode under `bf16-fast` against `bf16`** (perf-ledger K-110): the workbench's `gemma4-bench`
    entry has a drafter arm (built 2026-11-26), and the numbers of its first record (one run, RTX 3080 Ti) are in
    perf-ledger K-110. Left: the Playground's gemma4-bench page still fixes `speculative` off, and whether E2B's
    measurement notes on the card ("without the drafter" — `GEMMA4_MEASUREMENTS` in
    `tools/export-recipes/gemma4/card.py`) gain a measurement with the drafter is the maintainer's decision.
  - **A 4-bit rounding of SBV2's text encoder that is deterministic and nearer to f32 (filed 2026-12-03, the
    maintainer: pin the kernels now, try to improve later)**: the int4 encoder of `karume-sbv2-jvnv` (DeBERTa,
    GPTQ, the default preset's `i8+bert4`) has a relative L2 error of about 0.29 against f32 on its last hidden
    state, 6.5 times the int8 encoder's 0.044, and sequential GPTQ amplifies last-bit differences of the
    calibration forward until about a quarter of the 4-bit codes differ between two builds (another CPU's kernels,
    another thread count). Two such builds are as far from each other (0.34 to 0.38) as each is from f32, and the
    maintainer heard a different emotional rendering from a build on the AVX-512 kernels, with no collapse. The
    published values are held by the CPU kernel pin (`_shared/cpu_pin.py`), which rests on torch's implementation
    behaviour (a torch upgrade must re-check reproduction; a guarantee across CPU vendors, MKL's conditional
    numerical reproducibility, is not set). Candidates, none measured: a calibration computed in f64 or with a
    fixed summation order, a rounding without sequential error feedback, more bits on the layers that carry the
    error, int8 for the encoder where the size allows.
  - **Wan2.2's fixed-prompt embeddings depend on the bf16 compute path (filed 2026-12-03)**: umT5 runs in bf16 on
    the CPU, as the upstream does, and the AVX2 and AVX-512 kernels give embeddings that differ by as much as bf16
    itself costs against f32 (relative RMS 3e-2 to 7e-2; in the published asset the row of one token of
    `cat-dog-baking` is collapsed, 1.3e-1 for that prompt against 3.4e-2 on the AVX-512 kernels). The published
    tensors are held by the same pin. Computing them in f32 would be stable to about 1e-6 across kernels; it changes
    the asset, so the torch references and the sha256 rows of the fixed-prompt videos are made again with it.
  - **Small checks found while preparing 0.23.0 (filed 2026-11-19; none approved yet)**:
    - The Wan recipe has no build from published containers pinned by digest, which Anima's and Irodori's have: a
      rebuild needs the series, or series folders laid out from a mirror by hand (0.23.0 did the latter). Filed
      2026-11-20, after the release by the maintainer's ruling.
    - Nothing compares the versions of the five JSR packages with one another or with the `^` pins between them
      (`packages/models/deno.json`, `packages/convert/deno.json`): `verify_package_manifests_test.ts` compares each
      package's `deno.json` with its own `package.json` only.
    - `packages/runtime/tests/verify_test_imports_test.ts` names the packages in a hand-written pattern
      (`runtime|hub|safetensors|convert|models`), so a new package is added there by hand.
    - `tools/published-smoke` imports only `@karume/hub` and `@karume/models`; the other three packages are not imported
      by it directly.
    - The public-surface helper (`packages/runtime/tests/helpers/public-surface.ts`) writes
      `tests/fixtures/public-surface.json` under `KARUME_SURFACE=write` without creating `tests/fixtures/` when it is
      missing.
    - `tools/lang/check-doc-links.ts` accepts an absolute filesystem path as a link target: the facts and the fix
      candidate are in [known issues](known-issues.md) (the section on the link check).
  - **Found while adding EmbeddingGemma 2 (filed 2026-11-21; none approved yet)**:
    - The Families table of `tools/export-recipes/README.md` and `docs/assets-layout.md` have no row for the
      `embeddinggemma2` recipe and its upstream snapshot under `inputs/embeddinggemma2/`.
    - The attention hook of the Gemma 4 recipe refuses `attention_mask=None`, so the EmbeddingGemma 2 recipe carries
      a bidirectional hook of its own; one shared helper for the Gemma-line recipes is not built.
  - **Moving the pinned transformers from 5.14.1 to 5.23.0 (filed 2026-11-21; a task of its own by the maintainer's
    ruling of that day, each difference in a result confirmed one by one when it is done)**: the pin stays 5.14.1 for
    every dependency group and every per-run `--with` but the EmbeddingGemma 2 recipe's, which adds 5.23.0 per run. A
    trial move on 2026-11-21 was taken back; it locked with nothing published after 2026-11-14 (transformers 5.14.1 →
    5.23.0, tokenizers 0.22.2 → 0.23.3 and huggingface-hub 1.27.0 → 1.33.0, both required by it; uv has no standing
    cut-off here — a lock made with `--exclude-newer` records the option and a later `--locked` run fails until a
    plain `uv lock` removes it). What the trial found, the cases called red being red under 5.23.0:
    - The Gemma 4 recipe does not run on 5.23.0 (183 red cases): `Gemma4TextConfig` keeps `head_dim` /
      `num_key_value_heads` per layer (`global_head_dim` / `num_global_key_value_heads` are no longer attributes, and
      reading a per-layer attribute on the global config raises), the tiny test configs whose KV-shared layer has
      no earlier layer of its type are refused by the config, and `Gemma4UnifiedVisionEmbedder.forward` returns
      `BaseModelOutputWithPooling` (the projected features are `pooler_output`). Upstream's RoPE tables for E2B /
      E4B are bit-identical to 5.14.1's.
    - The Qwen3.5 text tower recipe does not run (15 red cases): `Qwen3_5GatedDeltaNet` no longer holds the
      instance attributes its rewrites replace (it calls module functions under the kernel-hub decorators), and the
      module no longer has `chunk_gated_delta_rule` or `is_fast_path_available` (`moss.text_embeds` reads the latter).
    - Upstream rewrote `torch_chunk_gated_delta_rule`: the exporter's copy (of 5.14.1) differs from it by up to
      3.7e-9 on under 2 % of the elements, so the bit-for-bit case of `test_gated_delta_scan.py` and the band case of
      `tests/test_gated_delta_fixture.py` are red; the runtime fixture `gated-delta-scan.safetensors` would get
      other bands.
    - umT5 attention now goes through the attention interface (SDPA by default; eager no longer upcasts the
      softmax to f32): the spelled-out encoder and its references are no longer bit-exact with upstream (8 red
      cases), and the published umT5 / Wan tokenizer assets record 5.14.1, so the distribution gates refuse them
      (`test_the_plan_passes_every_gate` is red) until they are regenerated; the Wan text embeddings would change.
    - Re-exported on 5.23.0, Anima's text encoder graph has 56 more nodes (a reshape after SDPA and a permute per
      layer, from `sdpa_attention_forward`) with bit-identical eager outputs; every recipe that exports through
      transformers' `sdpa` would change its graph at its next export.
    - tokenizers 0.23.3 folds the grapheme tables of Anima's T5 normalizer differently (newer Unicode data:
      `extend` gains 6 ranges and widens 2, `prepend` loses U+11A3A); `packages/models/tests/fixtures/anima-text/parity.json` and
      the distributed T5 table would change when regenerated. No check is red.
    - Not re-checked on 5.23.0 (assets absent here): the umT5, Wan and Qwen3.5 tokenizer fixtures, the MOSS stage-0
      records, the real-weight exports of siglip2, birefnet, depth-anything, deberta and
      sbv2.
    - Comments in `packages/models/src` still name transformers 5.14.1 as the source of truth (the T5 / umT5 /
      Qwen2 / Qwen3.5 tokenizers, the image preprocessing, the umT5 relative positions, Gemma 4 vision).

- **The move to maintained specs (ADR 0152) (filed 2026-11-15; ADR
  [0152](decisions/0152-maintained-specs-and-declared-numeric-requirements.md) accepted; the maintainer confirmed this
  order on 2026-11-15)**. Each item is its own commit with its behaviour tests. Item 1 has landed; what has landed of
  items 2 to 7 is described by the specs it cites. Left:
  2. **Records of a run** (the WGSL a test dispatches, `outputs/references/`, the verification cache's records):
     - A mismatch reports the differing bytes of the two artifacts; a distance per artifact type (pixels, samples,
       tensor values) is not built.
  3. **Kernel selection as one table per op and dispatch programs**
     (`packages/runtime/src/runtime/linear-strategies.ts`, `state-attention-strategies.ts`, `linear-program.ts`;
     [research 2026-11-15](research/2026-11-15-linear-splitk.md) for the split-K linear):
     - No op spec object was made: nothing would read it yet.
     - The fused attention was not reshaped: `attentionRoute`, `fusedAttentionViolation` and `attentionHeadMajorCopies`
       are already the single decisions its consumers call. Its kernels are not selected by level; its levels are
       recorded when item 4 selects by them.
     - The linear→static_quantize rule keeps its own conditions and its own builder; the verification cache does not
       read dispatch programs yet (the memory estimate counts a linear's node temporaries from its program).
     - WGSL snapshots of strategies other than reference kernels are still byte fixtures.
  4. **Requirement levels** ([spec/numerics.md](spec/numerics.md)):
     - The regression corpus ([spec/verification.md](spec/verification.md#the-regression-corpus)): entries for the f16
       compute paths and the 26B MoE graph (388 MiB per layer); rows for environments other than the development
       machine's; the kernel keys that only other step shapes select. Checking a `reorder` strategy inside its op band
       on the corpus's activations (replaying one op on values taken from an `exact` run) is built when a defect shows
       that the kernel checks' own inputs miss something (the maintainer's ruling of 2026-11-16).
     - The subgroup GEMV, the subgroup RMS reduction and the byte-plane GEMV are `reorder` strategies with no
       end-to-end gain measured on any adapter, so no geometry profile lists them and no Session selects them; they run
       through the private key `REORDER_STRATEGIES` (the kernel checks and tests). A measured gain lists a strategy in
       a table.
     - `reorder` beside `linearCompute: "a8"` / `"f16"` is accepted and leaves linear on the approximation's kernels.
     - The fusions at `exact` on a backend where a fused kernel does not give the unfused bits: recorded and accepted
       (the Metal ruling of 2026-11-11/12); no run-time check drops a rule.
  5. **Verification, second part** ([spec/verification.md](spec/verification.md#the-verification-cache); the default
     mode stays `record`):
     - Making `reuse` the default, after it has been used on the long end-to-end files (by 2026-11-16, 18 recorded runs
       had judged 2,560 predictions, 544 of them a reuse and none wrong, mostly of short files — counted only here), and
       the release rule "an uncached full run when the environment changed".
     - Leaving the runtime's host code out of the key of the models' e2e files (ADR 0152 decision 6) is put off (the
       maintainer's ruling of 2026-11-16): commits that touch the runtime touch kernels, tuning tables, strategy
       selection and fusion, rarely the executor alone, so it barely moves their re-run time (measured in commit
       `feaed7b6`), and a wrong classification would reuse a stale result.
     - Comment and whitespace changes no longer re-run a file: the code layer identifies a module by its syntax tree
       ([spec](spec/verification.md#a-modules-identity); built 2026-11-28, 3,037 → 2,293 s per commit over the last
       100 commits that touched the runtime — [research 2026-11-28](research/2026-11-28-verification-cache-ast-identity.md)).
     - Kernel changes re-running only the files that compile them is not built as written (the maintainer's ruling of
       2026-11-28): narrowing by the recorded kernels and the modules that write them saves 56 s per commit on the same
       commits, and it is unsound while kernel modules also hold selection predicates (`linear-gemv.ts`,
       `expert-linear.ts`). The lever left for commits that change selection, deriving each Session's dispatch
       programs without a device (an open point of ADR 0152; ceiling 1,458 s per commit), waits for the per-op
       dispatch programs of item 3 and is measured again with the same replay then.
     - What the key does not see ([spec](spec/verification.md#what-the-key-does-not-see)); a file whose every case is
       skipped writes no record, so it runs each time.
  6. **The workbench** (ADR 0152 calls it the harness; [spec/workbench.md](spec/workbench.md)). It stays a local
     application for tests and measurements on the maintainer's machines (the maintainer's ruling of 2026-11-19): no
     public build of it is hosted, and its production build keeps working as the spec describes. Left, in this order:
     - Where per-GPU evidence records are kept for good (`outputs/workbench/` is outside git; ADR 0147 follow-ups, code
       item 8, decides it).
     - The GEMV choices of the default profile and of the device tables
       ([spec/geometry-profiles.md](spec/geometry-profiles.md#the-gemv-choices-of-linear); perf-ledger K-110, K-112,
       K-113). Direction (the maintainer's ruling of 2026-11-18): the default keeps a row only where no measured device
       is slower with it than with the sequential GEMV, chosen over the records of every measured device, and a
       device's own best stays in its table. The ruling answered the RTX 5070 Ti, on which 51 of the default's 66
       parallel rows then derived to another choice (a median ×1.79 per dispatch — counted only here). The default's 22
       bf16 sequential exceptions (2026-11-18) and 17 bf16 parallel rows (2026-11-19) follow it by hand, and the three
       device tables are derived from their records against the current default (2026-11-19, and again under K-113's
       rules on 2026-11-21). Open:
       - the rule itself (to be proposed with the three devices' overlap in numbers), the generator deriving the default
         from records of several adapters, and GEMV sweep records of the devices collaborators measure. The rule has to
         say what removes a row of the default from a device's table: the derivation judges a candidate against the
         default's choice for the shape, so a device drops an inherited exception only when its records show the
         general variant ×1.10 faster in every group, and a device on which the row is slower by less keeps it;
       - the bf16 shapes that could take a parallel row of the default (`2560 × 256` and
         `1536 × 2048`; `8960 × 1536` is slower than the GEMM at 8 rows on the RTX 3080 Ti);
       - where a table's choice at `reorder` is slower than its choice at `exact` (the three devices' GEMV sweep records
         since 2026-11-17, per dispatch, read 2026-11-19; rows with packed activations are not measured; perf-ledger
         K-113): on `nvidia-ampere` 37 groups at 4 and 8 rows (×1.01 to ×5.06), shapes the two other tables hold
         row-blocked rows of their own for; on `nvidia-blackwell` only the output heads at 4 and 8 rows (int4 g32
         `262144 × 3840` of 12B ×1.44 and ×1.57, `262144 × 2816` of 26B ×1.48 and ×1.68, and the int8
         `262144 × 2560` no distribution ships), which a speculative decode's verify run reaches; on `apple-metal-3` 11
         groups, ×1.00 to ×1.12;
       - `apple-metal-3` matches only the Apple M2's description, and stays so (the maintainer's ruling of
         2026-11-20, from the Apple M5's records of 2026-11-19 —
         [research](research/2026-11-19-gemv-tables-across-devices.md) §7): an Apple adapter that reports no
         description gets the shared table `apple-metal-3-shared` (2026-11-23, ADR
         [0156](decisions/0156-shared-geometry-profile-tables.md)), which carries no GEMV choices, and the M5 with its
         description `apple-m5`, which carries the M5's own (from its GEMV sweep records of 2026-11-23). On the M2
         the default's 22 exceptions stay although per dispatch its records time the general variant faster on most of the shapes they
         time, because end to end they were faster (perf-ledger K-112); the per-dispatch comparison, the five
         exceptions `apple-metal-3` keeps and the shapes compared word for word on Metal are in
         [limitations](limitations.md) (the section on the linear GEMV family);
       - a table holds the field as a whole, so every table holds a copy of the default's thread target and general
         variant and of the rows its records do not replace: a change of those in the default regenerates every table
         that carries the field (a core-lane test catches the drift);
       - the memory estimate plans its fusions with the default profile's choices, so a table with parallel rows on
         more shapes makes it an approximation of that adapter's plan where a linear of such a shape feeds a
         `static_quantize` ([limitations](limitations.md); no graph of a Gemma 4 distribution has one). An estimate that
         takes the adapter's table, or its GEMV choices, would remove it;
       - the end-to-end decode with a device table since its derivation of 2026-11-19 is measured on E2B only, on
         `nvidia-blackwell` and `apple-metal-3` (perf-ledger K-110); `nvidia-ampere`, E4B, 12B, 26B and a speculative
         decode are measured with no table's choices since then
         ([research 2026-11-18](research/2026-11-18-blackwell-gemv-table-decode.md) is of `nvidia-blackwell` before
         that derivation), and `nvidia-blackwell` as regenerated on 2026-11-30 with no decode at all. What the planner
         (`--gemv-plan`) still lists against the current default on the records the tables were derived from: on
         `nvidia-blackwell`'s 84 records the int8 `262144 × 1536` case at one row (on the 85 of 2026-11-30, two int4
         g32 cases for the rule of two records, `1024 × 5632` and `2816 × 1024`, at 1, 4 and 8 rows — 180 candidate
         measurements —, and 2,958 in 145 groups that only a steady record fills); on `apple-metal-3`
         three cases at one row (int8 `262144 × 1536` and `1024 × 256`, int4 `3840 × 4096`); on `nvidia-ampere` 290 of
         the full set's 345 groups (counted only here);
       - no test runs a table's parallel rows on their own shapes on the development machine (an injected table would
         allow it): their evidence is the device's sweep records;
       - the choice between sequential variants a few percent apart moves with the records given, and the narrowed
         sweeps measured four hand-picked variants (the planner still lists the others);
       - **the rule of one steady record (built 2026-11-28 —
         [spec](spec/geometry-profiles.md#deriving-the-gemv-choices),
         [research](research/2026-11-28-gemv-adoption-rule.md)) and the embedded tables**: `apple-m5` and
         `apple-metal-3` are regenerated under it at ×1.065 from the GEMV records their headers cite (the maintainer's
         ruling of 2026-11-28; 2 and 11 rows changed, each choice the tables held kept). `nvidia-ampere`'s records are
         unsteady, so the rule of two records decides its every shape and gives its field back byte for byte.
         `nvidia-blackwell` waited for a second measurement on the RTX 5070 Ti and was regenerated on 2026-11-30, on
         the maintainer's ruling of that day that its one steady record of 2026-11-27 stands on its own: from the 84
         records its header cited and that one, at ×1.065, each choice it held kept — 12 sequential exceptions added and
         one bf16 exception's read-ahead changed, 5 parallel rows added and 23 row blocks set or moved (the spec lists
         them). A table derived at another margin takes it on the generator's command line (`--gemv-margin`), whose
         verdict lines also list what ×1.03 would change (15 decisions on `nvidia-blackwell`'s 85 records). Left:
         **a first derivation under the rule of one steady record is not a fixed point** (not fixed): on
         `nvidia-blackwell` the generator's first run gave two of the rows it added (int8 `262144 × 256` and int4 g32
         `262144 × 1024`) row blocks of 4, and a second run, with those rows in the table as the table's choices, moved
         both to 8; a third run changes nothing. The table was written by the second run;
       - left as they are after the implementation's reviews (2026-11-28), each open:
         - a reference whose re-timing pass throws makes its row a failure row, as a failed round does, so the group
           loses its candidates' gains and its class count (the conservative choice; leaving the re-timing absent would
           read the group untested);
         - the planner's batch runs its two passes in one workbench session, which the adjudication's same-session
           versus cross-session reading of the rule of two records cares about; the derivation does not read
           `session` yet;
         - a reading of the rule of one steady record names its record by path; the kernel fingerprint and the
           record's sha256 are reached through the row and the provenance, and a held check shows only as no
           `ruledOut`;
         - the explore set's quick look still screens at ×1.10 against the fastest of the class
           (`EXPLORE_QUICK_LOOK_MARGIN`), so a runner-up that either margin would adopt after the fastest fails at
           M = 4 or 8 may already be screened at M = 1 — not measured;
       - a device between steady and unsteady has no record: the class's 20 % is a point inside an empty band (the
         steady devices' records read at most 15.2 %, the RTX 3080 Ti's at least 31.8 %), no integrated GPU, no thermally
         limited laptop and no unsteady device in a browser was measured, and the six RTX 3080 Ti records of 12 or 13
         groups that read as steady show what a wrong call costs (2 of 74 adoptions harmful);
       - a pair gate (a row's quick time against its final time, within ×1.05) made one record of the RTX 3080 Ti as
         safe as two in the replays, measured on that one unsteady device only: not in the rule;
       - the row block's thread target at `exact` per device stays its own item (the rule for the thread target from
         the `row-blocks` set, below).
     - The benchmark page for collaborators (`apps/benchmark`, [the spec](spec/benchmark.md)) is built and has run
       under Node + Dawn only. Open: a run in a browser on the development machine and on a collaborator's device
       (two-level progress, the estimate, the download at the end, a cancelled run); where it is hosted (a static
       host adds no COOP / COEP headers, and a build from a tree with uncommitted changes marks every record
       `dirty`); a check before the run that the browser's GPU timestamps are not rounded (today a note after it);
       sending the file from the page (by hand for now — the maintainer's direction of 2026-11-26); and whether a
       record of the explore sets joined with a full record should count a skipped row as no observation, as it
       does now.
     - Improvements to the benchmark page (filed 2026-11-27, the maintainer's request after a run in Chrome on the
       RTX 5070 Ti lost its results to a page reload):
       - Resume: a run that a reload or a closed tab interrupts continues from the cases already measured instead
         of starting over (what caused that reload is not established; the dev server's hot reload is suspected).
       - Fewer words and less specialist explanation; the page reworked around what the run shows:
         1. the title "Karume Benchmark";
         2. after a button to go on, a screen that shows the GPU and the environment and lets the collaborator
            confirm or correct them (with a list of candidates);
         3. an optional guide to the browser's WebGPU developer settings;
         4. once started, one square per measured item, many at a time, coloured by state: a faster choice found
            (blue), the default kept (green), running (white), failed (red).
       - Conditions under which timing is steadier, held for the length of a run (filed 2026-11-28, the
         maintainer's request): the page already holds a screen wake lock (`apps/benchmark/src/wake-lock.ts`) and
         records whether it held and how long the tab was hidden; left are entering full screen for the run
         (the Fullscreen API), showing before the start which of the conditions hold, and recording full screen
         in the file beside the wake lock.
     - Per-adapter tables from sweeps beyond what has landed (the GEMV sweep and its derivation, the generator's
       `--gemv-records` and `--gemv-plan`, the K-88 skeleton forms as geometry-sweep candidates —
       [spec/geometry-profiles.md](spec/geometry-profiles.md)). Open:
       - the Apple tables (2026-11-23, ADR [0156](decisions/0156-shared-geometry-profile-tables.md); `apple-m5`'s GEMV
         choices are derived from the M5's GEMV sweep records, done 2026-11-23): an M2 full geometry sweep, which
         re-derives `apple-metal-3`'s tile families (carried from records of `karume-geometry-sweep/3`, below) and the shared table
         `apple-metal-3-shared` with every candidate timed on both devices (the M2's records of 2026-11-23 time only the
         M5's adopted geometries); the M1, M3 and M4 are not measured; a rule for a shared table's GEMV choices and
         attention key axis (a shared table derives neither);
       - the geometry sweep does not survive a device lost to Metal's command-buffer time limit (it stops, and every row
         of the case it was running is recorded with the device-lost error); once it does, check whether the provisional
         rule "a family one device covers only in part keeps the default in a shared table" is still needed at all (ADR
         [0156](decisions/0156-shared-geometry-profile-tables.md) addendum 2026-11-24);
       - the tile families of `nvidia-ampere` and `apple-metal-3` are carried over from records of
         `karume-geometry-sweep/3`, which no longer derive a table: each is derived again from a new sweep on its
         device, the `gemm` and `conv2d` families from one that measures the K-88 forms (on the RTX 3080 Ti a case of
         that sweep heats the card: in chunks);
       - the K-88 shapes (the Gemma 4 prefill linears, the Wan2.2 and anima VAE conv2d) as cases of the sweep's case
         sets, which moves those families' case-set versions;
       - the two drafter shapes with a large gain whose row-block baseline was unsteady (`256 × 2048`, `256 × 5120`),
         and a parallel form of the int4 output heads that is not slower at four and eight rows (perf-ledger K-101);
       - the bf16 output heads, whose general variant ran at two speeds from record to record on the RTX 3080 Ti: under
         the rules of K-113 a candidate there is read against the variant's fastest time, and one that itself ran at
         two speeds is not adopted (bf16 `262144 × 2560` at one row);
       - a rule for the row-block thread target from the `row-blocks` set; the shared sequential keys whose cases
         disagree (the key has no group length); the packed rows (not measured); the integer and byte-plane GEMV
         tables, which are still in the kernel source;
       - the geometry sweep's rounds taken geometry after geometry (interleaving them as the GEMV sweep does needs a
         steadiness rule from evidence to replace the drift ratio its derivation reads); its derivation accepting or
         refusing a record per op family (the record's measured-candidate fingerprint is one value per record); the
         quick look on the geometry sweep's evaluation set `k88`, whose summary compares every candidate with the
         table's (run it at margin 0).
     - **The GEMM tile from the grid fill** (filed 2026-11-28, the maintainer's item; ADR
       [0157](decisions/0157-gemm-tile-from-grid-fill.md) accepted 2026-11-28, perf-ledger K-116,
       [research 2026-11-28](research/2026-11-28-gemm-grid-fill.md)): the tile of linear, matmul and bmm chosen from the
       dispatch grid's workgroup count by an optional table field instead of the M buckets. The field, its checks and
       the selection at the three call sites are built
       ([spec](spec/geometry-profiles.md#the-grid-fill-rule-of-the-gemm)), and so is the sweep's `grid` set that times
       the ladder ([spec](spec/workbench.md#the-geometry-sweeps-grid-set)), and the derivation of the two integers with
       the generator's `--grid-records` ([spec](spec/geometry-profiles.md#deriving-the-grid-fill-rule)). G4 is done
       (2026-11-28): `nvidia-ampere` carries the field, (256, 48), derived against its bucket-only table from the two
       grid records of the RTX 3080 Ti kept at
       `outputs/workbench/node-nvidia-geforce-rtx-3080-ti/geometry-sweep_2026-11-28T05-13-00.json` and
       `…T05-21-20.json` (outside git), its header still citing its 24 GEMV sweep records (the generator given both).
       A first adoption the same day was taken back; the maintainer then ruled its three open points: a GEMM with a zero
       dimension takes the bucket tile of M (the lookup no longer refuses it — a Session with a zero-element tensor
       runs on that adapter); the seven tests that read this machine's tile by the M buckets expect the call sites' one
       lookup (`gemmShapeGeometry`); the k88 set's candidate list moves with the field. This machine's 8 corpus census
       rows that the tile moves are rewritten, every output row unchanged in the full `vp test`. Pitfall kept: a
       derivation with `--grid-records` on a table that carries the field reads today's tile as the rule's own, so no
       pair clears ×1.05 and the regenerated table carries none — derive against the table without the field. The
       end-to-end Session A/B against the same table without the field (K-116's kill criterion) kept the rule on
       2026-11-28: Depth Anything v2 ×0.849 and SigLIP2 so400m ×0.853, the other targets under the 5 % line, every
       output identical ([research 2026-11-28](research/2026-11-28-gemm-grid-fill.md) §6). Left:
       - G6: other devices. Built (2026-11-29): the grid set times the ladder with the skeleton forms where a case's
         kernel takes them and every registered table's own tile of a case's M, and the derivation gives each ladder
         step a form (only at a geometric-mean gain of at least the pairs' ×1.05) or keeps it plain, weighs the pairs
         over that ladder and over the plain ladder (always a candidate; the lower weighted time is written, the plain
         one on a tie) and names a tile as its kernel runs it, so the grid records of a device whose table carries
         forms or a tile off the ladder derive its field (the RTX 3080 Ti's five-tile records of 2026-11-28 still
         derive `nvidia-ampere`'s (256, 48), plain). Dry run on its two records of the new set (2026-11-29, against
         the table without the field, not written): step 0 takes `tas-tb-un` (×1.304), steps 1 to 4 stay plain
         (`tb-un` ×0.994 to ×1.007), and (128, 48) over that ladder at ×0.772 is written over the plain ladder's
         (256, 48) at ×0.931. `nvidia-ampere` was regenerated from them on the maintainer's go (2026-11-30): its
         field is (128, 48) with step 0 in `tas-tb-un`; the two census rows of this machine's corpus runs that the
         new keys move were recorded again, their output rows unchanged.
         `nvidia-blackwell` takes no field (dry run of 2026-11-30 on the RTX 5070 Ti's two grid records of that day,
         both steady, the table unchanged): step 0 takes `tb-un` (×1.154), steps 1 to 4 stay plain, and none of the 35
         pairs qualifies over either ladder. The lowest weighted time is (128, 128) over the ladder with the steps'
         forms at ×0.976, refused because two heavy cases get slower than the table's own tile beyond the tolerance
         (`grid-linear-m729-n1152-k1152-wf32` at ×0.862 and `grid-linear-m768-n2560-k10240-wi4g32` at ×0.897), while
         others gain much (`grid-linear-m768-n128-k2816-wi4g32` ×3.549, `grid-linear-m768-n256-k1536-wbf16` ×2.992):
         the rule's two thresholds do not separate the two groups on this device. A rule of another shape for it is
         not designed.
         The two Apple tables take no field either (dry runs of 2026-11-30, two grid records of that day each, the
         tables unchanged): on `apple-metal-3` (the M2, both records steady) every step stays plain — a skeleton form
         is slower than the plain tile on `grid-linear-m1370-n384-k1536-wf32` at every step (×0.390 to ×0.863) — and
         the lowest weighted time of the 35 pairs is ×1.165 at (480, 32), slower than the table's M buckets; on
         `apple-m5` (both records unsteady, so each is evidence only beside the other) steps 1 and 2 take
         `tas-tb-un` (×1.064, ×1.108) and the lowest weighted time is ×1.003 at (128, 48), refused on
         `grid-linear-m512-n1024-k1024-wbf16` (×0.863 against the table's tile). `apple-metal-3-shared` takes no
         field (a shared table). With that every other registered table has been derived from its device's grid records:
         `nvidia-ampere` alone carries the field;
       - outside the rule's scope, each its own item if taken up: the i8a8 linear (keyed by M only too, not measured
         at small N), the states-shaped and row-block attention (they read the default bucket table directly), conv1d /
         conv2d / conv3d and the fused attention's fixed fields.
  7. **Weights from outside the exporter** ([spec/single-file.md](spec/single-file.md),
     [spec/convert.md](spec/convert.md), [spec/safetensors.md](spec/safetensors.md); manifest `karume/6` — ADR
     [0153](decisions/0153-manifest-v6-name-map.md)). `fromSingleFile` on the pipelines, the counterpart of diffusers'
     `from_single_file`: a single file is converted while it loads, against the plan of a preset of a distribution's
     manifest, and keeping the result as a `krm` is optional (the maintainer, 2026-11-17). The format readers are their
     own packages (`@karume/safetensors`, later `@karume/gguf`) and the shared part is `@karume/convert`; hub and models
     hold no reader. GGUF is deferred ([research 2026-11-16](research/2026-11-16-gguf-and-quantized-kernel-generation.md):
     what its types need from storage and kernels); the ledger's symmetric-only rule (no zero point) is re-evaluated when
     a format that needs a minimum is taken up (the maintainer, 2026-11-16). Built for Anima. Left: writing the
     converted container as a `krm` from a pipeline (designed next; `retainConverted` keeps it in host memory only);
     `fromSingleFile` on the other families; int4 targets; LoRA merged before quantization (Anima, then Wan2.2); the
     runtime's `parseSafetensors` moved into `@karume/safetensors`, early, so that one parser reads the header (a
     breaking change of the runtime's surface); a GPU run with an F16 file of the base's 28 blocks (none is at hand);
     example apps per model on request.
  - **Specs** are written as each part lands; the existing `ir-v2.md`, `container-v1.md` and `quantization.md` move
    under `docs/spec/`, one move per commit.
  - **To decide**: the open points of ADR 0152 (its section "Open").

- **Anima-2.9B — the first publication of `karume-anima-2.9b` (filed 2026-11-24; published in 0.24.0)**. The recipe
  builds the layer-expanded model into a repository of its own (ADR [0087](decisions/0087-anima-official-extra-repos.md)
  addendum of 2026-11-24 — a modified model, not a fine-tune), under the ADR 0154 names: the local mirror
  `models/karume-anima-2.9b` holds its six presets, with the text stack referenced from `karume-anima`. Its defaults are
  28 steps at CFG 4 (the maintainer's visual verdict of 2026-11-24 — the low end of the upstream card's 28–50 steps,
  CFG 3.5–5). The RTX 3080 Ti has a sha256 row for its default preset (512², CFG 4, 20 steps passed explicitly, the base's
  check knobs — `e2e_anima_test.ts`), and its fusion counts at 40 blocks are pinned (`e2e_anima_fusion_counts_test.ts`).
  The maintainer's visual A/B of `bf16` and the default `bf16+dit8-a8-attn8-s16` (ADR 0147 decision 3 (2); seeds 42–45 ×
  three prompts at 1024², 20 steps) found no problem (2026-11-24). A second row runs the distribution's own defaults
  (`anima-2.9b-preview-v1-defaults`, 512²). The licence rows of its ledger block are closed (the maintainer's ruling of
  2026-11-24: CircleStone's current text is bundled, the author is not asked), and its card quotes the upstream card's
  description of how the model was made. Left, in order:
  - `bf16-c16` has not run on the 2.9B (the e2e case `base-cfg-bf16-c16` runs it on the base); the A/B band is the
    base's only.
  - A browser check in the Playground (RTX 5070 Ti, M2): the default preset downloads 4.02 GiB, its DiT weights are
    2,666 MiB.
  - `tools/export-recipes/anima/eval_dist.py` (the evaluation distribution of the rejected i4 experiment — perf-ledger
    Q-9) no longer runs: it reads every role from series under `outputs/series/`, and the base text stack, the
    tokenizers and the published models' series are no longer kept there (distribution builds read the published
    mirrors). Its tests pass because they build their own series. **Filed only** (2026-11-24): make it read the
    borrowed roles from the mirrors, or retire it with the experiment.

- **The model cards and notices across repositories (filed 2026-11-24, the maintainer's request; after the 0.24.0
  release)**. How a distribution repository's `README.md`, `NOTICE.md` and `LICENSE.md` are written is the spec
  [distribution-cards](spec/distribution-cards.md); the rules every published repository satisfies are checked by
  `tools/export-recipes/tests/test_dist_driver.py`.
  - **Built on the maintainer's twelve rulings of 2026-11-27**: the generators of all nineteen
    repositories follow the spec — license names, full-commit pins, the Gemma license link, the fenced primary text,
    the upstream-card bullet, repository IDs in the notices, the publishers' spelling, one section order, the runtime
    sentence, the `base_model` of fetched components, verbatim quotations of the upstream cards, and dated measurement
    notes in place of measured preset descriptions. The sixteen outside Gemma 4 were built on 2026-11-27 (review
    material `outputs/misc/cards-stage2-2026-11-27/`, untracked), the three Gemma 4 ones (the `gemma4` and
    `gemma4_qat` recipes) on 2026-11-28: the mobile card's common sections, usage and tags, links in place of
    code-font repository IDs, the notices opened through one helper that names the models a build holds, Google's QAT
    note quoted on `karume-gemma4-qat`, and `karume-gemma4`'s attribution stating its int8 drafters (review material
    `outputs/misc/cards-gemma4-2026-11-28/`, untracked). After that material was drawn, both Gemma 4 QAT cards came
    to name each tokenizer pin's glitch-token fix by its commit title, pull request and date, attributed to no one
    (ruling of 2026-11-28; `karume-gemma4-qat` for E2B, E4B and 12B, not 26B).
  - **Uploads**: eighteen of the nineteen repositories were re-uploaded on 2026-11-29 on the maintainer's approval,
    each with `README.md`, `NOTICE.md` and `LICENSE.md` only, plus `karume.json` where a preset description moved
    into a note (`karume-irodori-v4-small`, `karume-irodori-v4.1-small`, `karume-irodori-v4.1-small-mf`,
    `karume-sbv2-jvnv`, `karume-wan2.2`, `karume-gemma4` and `karume-gemma4-qat-mobile`). Those seven manifests
    were not rebuilt: only each preset's `label` and `description` were replaced with what the recipe writes now,
    every other byte kept (their `generator` and reference revisions are the earlier build's), and no weight part was
    sent — each repository's file tree before and after differs in the uploaded paths alone (review material
    `outputs/misc/cards-upload-2026-11-29/`, untracked). The cards carry the usage section's line on the per-preset
    query, which names a method the released 0.24.0 packages do not have yet. `karume-gemma4-qat` followed on 2026-11-30 with 26B's drafter
    parts, which its manifest names (approved then; its tree differs in the three added parts, the four files and
    the LFS rules of the new parts in `.gitattributes`). The package pins moved in 0.25.0 (2026-12-01), every one of the nineteen to its repository's
    main. That release's rebuild rewrote five of the seven patched manifests with the weight parts unchanged (the
    three Irodori ones, `karume-gemma4` and `karume-gemma4-qat-mobile`, and `karume-irodori-v4-large`'s with them,
    since it references `karume-irodori-v4-small`); `karume-sbv2-jvnv`'s and `karume-wan2.2`'s stay patched, their
    `generator` naming the earlier build, because the development machine holds neither SBV2's upstream inputs and
    series nor Wan2.2's series — rebuilding them is a re-export, filed with the next change to either recipe. Both were
    re-exported on 2026-12-03 from the pinned upstream snapshots and assembled with `generator` `karume/0.25.0`:
    every weight and tensor equals the published one once the two recipes whose values depend on the CPU kernels
    (`deberta.export`, `wan.text_embeds`) compute on the AVX2 kernels with 6 threads (`_shared/cpu_pin.py` — the
    development machine's CPU changed from AVX2 to AVX-512 on 2026-10-05, and without the pin the int4 text encoder
    and the text embeddings come out different). SBV2's containers differ from the published ones in part 1 alone
    (the descriptor gained `provenance.upstreamRevision`), Wan2.2's in nothing but the manifest's `generator` and
    the revision of `karume-umt5-xxl` it references; Wan2.2 keeps the published `text_embeds.safetensors` (a
    rebuilt file has the same tensors and other metadata, and its sha256 is tied to the torch references). Both were
    uploaded on 2026-12-03 on the maintainer's approval (`karume-sbv2-jvnv` main `a15d90af…`: the 26 first parts,
    the card and the manifest; `karume-wan2.2` main `ae022e53…`: the card and the manifest; each main equals its
    local mirror file for file). Left: the two entries of the packages' pins, which still name the commits of
    0.25.0 (the bytes a preset loads are the same but for the descriptors' added provenance field). The release's uploads sent
    manifests and cards only, so no weight part moved and there is no fragmentation to record; the published smoke
    passed on Node and on Deno (19 manifests and SBV2's `fromPretrained`). `karume-depth-anything-v2`'s line on Base and Large now cites the `license` of the
    model cards of `Depth-Anything-V2-Base-hf` and `-Large-hf`, each pinned at the commit read (the maintainer's
    ruling of 2026-11-30; uploaded on 2026-12-01).
    `karume-birefnet-hr`'s line on its training data now cites the terms of use of DIS5K (whose subsets the upstream
    card names), quoting their "Intended use" sentence from the dataset's repository pinned at the commit read, in
    place of the line on datasets distributed for research purposes (the maintainer's ruling of 2026-12-01; uploaded
    that day).
  - **Examined one by one on 2026-12-01 and left as they are** (none waits on a ruling):
    - Upstream statements in the recipe's words: `karume-lucida`'s explanation that the m35 variant has `Normalize`
      folded into its first convolution agrees with the table cell of the upstream card it comes from, and
      `karume-anima-2.9b`'s summary of the recommended steps and guidance agrees with the upstream's numbers.
    - The NVIDIA notice of the Anima texts writes bare URLs; it is ruled wording (rulings 39 a / 40 a, 2026-10-29).
    - The changes bullet cites a clause on the Apache 2.0 cards alone (§4(b), the Gemma 4 cards among them): the MIT,
      CircleStone and NVIDIA texts have no clause on stating changes to cite.
    - `base_model_relation` is decided per family (derived in birefnet, from every stored dtype on the regular
      Gemma 4 card, `quantized` elsewhere). It only places a card in the Hub's model tree, and `quantized` is right
      for a card that stores quantized presets; unifying the rule would need SBV2's source dtypes read and buys
      nothing else.
    - `karume-wan2.2`'s `base_model` leaves out the Wan2.1 checkpoint its two text assets come from: it is not a model
      Wan2.2 derives from, and the attribution section states it.
    - The measurement notes give the GPU of the August measurements as the development machine's at the time (NVIDIA
      GeForce RTX 3080 Ti). The records of 2026-08-12 and 2026-08-20 name no device; the research records of
      2026-08-11, 2026-08-19 and 2026-08-21 name that GPU on the same machine, and the Intel Arc B570 first appears
      on 2026-09-20. The SBV2 notes measured on a voice of
      another distribution name it "another Style-Bert-VITS2 JP-Extra voice". The q4_0 QAT E2B / E4B notes of
      2026-11-04 name the RTX 3080 Ti under Node with Dawn as the recipe's comment recorded the run; the records
      themselves (`outputs/diag/gemma4-lines-2026-11-04/legA/`) name no device.
    - Preset labels that rank quality ("Highest fidelity (f16 synthesis)", "Balanced") are labels, not descriptions,
      and were left.
  - **Left as they were, outside the published texts**: the local umT5 intake card changed only through the shared
    helpers; the notice of the Anima evaluation distribution (`anima/eval_dist.py`) lists `OFFICIAL_MODELS`.
  - **Left as they were in the Gemma 4 texts**: `karume-gemma4-qat`'s `## Long context` states its measurements
    (research 2026-11-05 and 2026-11-06) with the device and without the dates — a family section, not a preset
    description.
  - **Proposals**: v4-Large's preset timing and the listening behind its default (ADR 0151, 2026-11-14) as measurement
    notes on its card; the dates of `karume-gemma4-qat`'s long-context measurements in its section; the mobile E2B
    `i4-fast` measurement of the same B570 run as E4B's (research 2026-09-26-gemma-flag-bench) as a note — its
    description never carried one, so none was added.

- **Keep bf16 where the upstream is bf16 (filed 2026-11-17; the maintainer's direction; for Anima decided 2026-11-18 —
  ADR [0154](decisions/0154-anima-bf16-preset-names.md))**. A component whose upstream checkpoint is BF16 and that a
  preset does not quantize to integers is stored as bf16, the upstream bits, instead of being rounded to f16: what a
  preset does not ask to quantize follows the precision of the source (bf16 execution: ADR
  [0131](decisions/0131-bf16-weight-execution.md)). Anima follows it in the recipe, the TypeScript side, the local mirrors
  and the RTX 3080 Ti's sha256 rows (CHANGELOG 0.23.0); the maintainer approved the default preset's images, the
  notice text and the preset labels and descriptions on 2026-11-19. The numerics check of bf16 storage computed in f16
  (`packages/runtime/tests/gpu_f16_compute_test.ts`) has not run on D3D12 or Metal.
  - MOSS-Image (its BF16 DiT and text encoder ship only as int8), the Gemma 4 E2B drafter (int8 only) and the families
    whose upstream is F32 (Irodori, Wan, Lucida — stored as f16): bf16 presets for them are, in the maintainer's position,
    probably not done — they run well quantized, and bf16 for them would be too heavy for a browser.
  - Still to inspect: the families whose upstream dtype was not read (SBV2's front and voice),
    and whether the `:wbf16` GEMM kernels (M > 1) have their geometry per adapter: the geometry sweep's linear cases
    measure f16 storage only (`CaseWeight` in `packages/runtime/src/tune/cases.ts`); the GEMV side has bf16 rows.

- **ADR 0147 follow-ups — numerics and kernel adoption (filed 2026-11-10; ADR [0147](decisions/0147-numerics-and-kernel-adoption.md)
  accepted; the order among them and against the other items is the maintainer's)**. Code items 1 and 2 (the three
  fusion keys out of `SessionOptions` and out of the manifest vocabulary) landed on 2026-11-15. Code item 3, the Session
  canary, is not built (ADR [0152](decisions/0152-maintained-specs-and-declared-numeric-requirements.md) decision 3). The remaining items keep
  their numbers. Each code item is its own commit with its behaviour tests and states its blast radius:
  - **Code** (the decisions name what each changes):
    4. **Done (2026-11-28).** The derived applicability check at admission replaces the twelve `FamilySessionPolicy` tables: one pure runtime
       function shared with the recipe builders' predicates; the structurally impossible combinations of decision 7 move
       from the first run to admission (tested with a fetch spy); the linear rejections become one shared violation function
       used by admission, `buildLinear` and the estimate; `WRITERS` exhaustiveness, the error type by origin and the routing
       to component Sessions stay (decision 7). MOSS-Image's knob table stops gating, and in the same commit a test compares
       the `session` each preset declares in the distribution mirror with the knob values its checks were run on.
       Built: the runtime function (`sessionOptionApplicability`, `packages/runtime/src/runtime/option-applicability.ts`,
       exported from `packages/runtime/mod.ts` as the admission check of upper layers) with the linear rejections as
       one function (`linearComputeViolation`) that the selection, the i8a8 program and the estimate call, and a GPU-free
       gate over every preset of the local mirrors (`packages/e2e/tests/e2e_option_applicability_mirror_test.ts`);
       MOSS-Image's knob table no longer gates, and `packages/models/tests/moss_preset_test.ts` holds the mirror's
       presets to the knobs their checks ran on. Every family's admission judges the composed settings on its
       receiving Sessions' part 0 (`resolveSessionOptions` over the family's `*_SESSION_ROUTING` —
       [spec/numerics.md](spec/numerics.md#which-options-a-graph-accepts)), with fetch-spy tests for anima, MOSS-Image and
       Gemma; the tables are gone.
    5. **Done (2026-11-29).** The fixed override type, `SessionSettings` (the eight numerics options of `SessionOptions`, not
       narrowed per family), replaces `SessionOverrides` and is the one nested `session` option of Gemma 4, Anima and
       Irodori (their options of their own removed and refused by name — announced as breaking in the CHANGELOG);
       Gemma's `fullStateStorage` is composed and judged with the other keys. The public query: every class with
       `fromPretrained` has `sessionSettingChoices` (no GPU; the manifest, part 0 and what admission reads, on the
       first half of the load with the family's own load shape and admission —
       [spec/numerics.md](spec/numerics.md#the-per-preset-query)); the runtime's vocabulary is exported
       (`SESSION_OPTION_VALUES`); the mirror gate holds the query to admission on every distributed preset and its Sessions to
       the gate's own table of the components a default load opens. The card generators write the one line on how to query (the cards go out with
       the uploads of "The model cards and notices across repositories"). Left: `@karume/hub` keeps its own value lists
       (`LINEAR_COMPUTE` and the others in `packages/hub/src/manifest.ts` — hub does not depend on the runtime); the
       device report of decision 7 ("which values would switch on this device") joins the query with item 6.
    6. **Done (2026-11-29).** Device fallbacks become warned switches, and the query reports them (decision 8, and
       decision 7's device report left from item 5). Built on the current structure, not on the strategy registry
       ([spec/numerics.md](spec/numerics.md#what-a-device-switches)): one runtime derivation of the switches from a
       device's facts (`deviceSwitches`, `DeviceFacts` — plain JSON data — read with `deviceFacts(gpu)`), applied by
       Session construction before anything derives from the options and by `applyDeviceSwitches`, which warns once per
       device and key; f16 without `shader-f16` runs `"f32"` (the throw is removed), with the refusals judged on the
       requested values (a linear's at the first run's plan step, before fusion, on every linear of the plan); the
       attention dp4a canary's untrusted verdict runs that attention in f32 and its `emu-exact` verdict warns once; the
       online attention's three-dispatch fallback for the device warns once (`decideAttentionRoute`);
       `acquireGpu({ shaderF16: "available" })`; in `@karume/models` a manifest's `gpuFeatures` is a request — a
       self-acquired device asks for `"available"`, a shared GPU's switches are told at admission after its refusals and
       before any weight part is fetched, and the limits stay a requirement; and the query's device report —
       `sessionSettingChoices` given `device` (checked at the query's boundary) says per verdict and receiving Session
       which settings switch, to what and with the Session's warning, how each online attention
       runs, which device features its kernels use where the device has them (`subgroups`,
       `packed_4x8_integer_dot_product`) and whether the attention canary decides part of it, all from the runtime's
       `deviceReport` (the functions Session construction calls). Left:
       - the subgroup forms (`REORDER_STRATEGIES` `rmsNorm` / `linearGemv`) still throw — they are no public option
         since 2026-11-15, so their fallback is decided when a per-adapter table lists one;
       - the memory estimate does not apply the switches: S runs in f32 after an f16 or untrusted switch (an f16
         `attentionCompute`, or a8 with `attentionScoreStorage: "none"` after an untrusted canary verdict), so the
         memory a Session takes can exceed its estimate;
       - the warn-once key is per device, not per head depth or per set of switched keys: the first Session's text
         stays — a later `attentionCompute: "f16"` switch after a `linearCompute` one is not printed (it shows in that
         Session's diagnostics and the pipeline keys),
         the untrusted warning's `"none"` clause only when the first a8 Session asked for it (its advice, and the
         inexact notice's, is written for that first Session's score storage too), and the online fallback is told
         for the first head depth only;
       - a refusal that depends on the online attention's route, which predates this item: a8 with
         `attentionScoreStorage: "none"` at D = 128, N above `LINEAR_I8A8_MAX_K` and N % 4 ≠ 0 is refused ("N exceeds
         the i32 reduction guard") on a device the online kernel fits, and passes on the three dispatches of a 32 KiB
         device without subgroups (the refusal reads the route, which reads the device);
       - the online attention's fallback to the three dispatches shows in its warning and the pipeline keys only: a
         Session's `diagnostics().deviceSwitches` records the switch table's rows (2026-11-30), not that route;
       - the query reports on facts read from an acquired device or given by hand: no reader for an adapter before
         acquisition is built.
    7. Run-time canaries for linear and conv3d a8's dp4a choice and for online attention's `sg32` / `wg` choice on devices
       where the path is requested (decisions 6 and 9).
    8. `/kernel-check` (the workbench's `kernel-check` entry) covers the default kernels; where the per-GPU evidence
       records are kept for good is decided with it (decision 9).
    9. Wiring (decision 7): **done** for gemma, which hands every resolved quant setting to its target and drafter
       (2026-11-28). Wan's text stage stays at `{}`: wiring umT5's options into it is part of the umT5 `i8-a8` work
       that follows the root fix (perf-ledger K-80 / K-81), not of this item.
    10. `packedStaticQuantize` passes NaN through (so it becomes exact) (decisions 2 and 5).
    11. `packedStaticQuantize` and `integerGemv` assessed against decision 6's test (certainly on / off);
        each that fails becomes a string union at the next breaking change of this area or at 1.0, whichever comes first.
    12. GPU checks: no grid-stride kernel's numbers depend on the workgroup count (a `LIMIT_CAPS` Uint32 test); bit identity
        under an injected geometry profile (decision 8, device-driven choices).
  - **Checks**:
    1. Fault injection on the core ops (matmul, conv, …) for check C (decision 4).
    2. Gemma's E2E self A/B check, held under the grace clause until it exists (decision 2).
    3. The grace clause's missing points: parallel GEMV's ④ and worst-case record; the subgroup32 reductions' ② and ④
       (decision 2).
    4. The checks of decision 4 (A, P, F, B, G, E): before a `KARUME_UPSTREAM_PARITY` file is retired it is mapped to its
       replacement (a file without one keeps its opt-in lane); patch fidelity for the recipes without a `--verify` mode
       (deberta, gemma4, gemma4_qat, irodori, moss, qwen3_5 on 2026-11-09); deviation records per
       family, starting from BiRefNet's post-processing (ADR 0125) and Gemma 4's vision masks (ADR 0144 decision 1).
  - **Records**: Wan2.2's untiled VAE distance (torch tiled against untiled on the same latents — an ADR 0121 addendum and
    ADR 0147 decision 10); the inventory of published presets with no recorded verification (the self A/B check, the
    census-table row, the quality record — human, machine or none; for example the regular Gemma 4 `bf16` default has no
    recorded human review, ADR 0128 addendum 2026-11-04, while decision 3 (2) never skips the default preset's); the full
    inventory of device-driven choices of 2026-11-09 into `docs/research/` (decision 8); the first per-GPU evidence records on
    the two everyday environments (decision 9).
  - **For a later ruling**: whether Anima's sha rows, recorded on its practical preset, move to its reference preset (decision
    11; re-recording needs the GPU); the wording of ADR 0126's re-entry condition 2, which names the
    acceptance tables decision 7 removed (changed only with the maintainer's agreement); whether the old rule "a band's
    derivation table sits in the docstring of the test constant" (ADR 0058 decision 4 ②, not restated by ADR 0147) should be
    restated.
  - **Stale statements found on 2026-11-09 (report only, not yet fixed)**: the `DECIDED` comment above the parallel shapes of the default profile (`linearGemv.parallelShapes`, then `PARALLEL_SHAPES`)
    ("only measured shapes are eligible") against its 22 rows marked unmeasured (ADR 0098 decision 4 was re-graded to SHOULD);
    ADR 0111 decision 2's list of tables; the table comments of gemma (`session-options.ts`) and anima (`pipeline.ts`);
    `session_options_test.ts` checking "all 10 families" (moot once the tables go); ADR 0033 decision 4's test
    cite; ADR 0132 decision 5's v1 workgroup-storage figures (the v2 figures are in its later addendum); the unreachable w4a8 `k % group`
    check; the online kernel's `:emu` against `:dp4aEmu` in the other i8a8 pipeline keys.
- **Fusion-rule mechanisms — the rule list, rules from outside the runtime, comparisons in tune (design approved
  2026-11-11: `.claude/reviews/2026-11-11_extension-mechanisms/DESIGN.md`, not tracked by git)**. Built: the rule list
  with its test-only switch, the fusion candidate search, fusion rules from outside the runtime (ADR
  [0148](decisions/0148-external-fusion-rules.md) and its addenda), the session A/B of `@karume/runtime/tune` with the
  workbench's `session-ab` and `gemma4-session-ab` entries, and two rules the pipelines pass by default:
  `models/ew_chain` on the MOSS-Image DiT ([perf-ledger](perf-ledger.md) F-13) and `models/vae_rms_silu` on the Wan
  and anima VAE decoders (V-10). The gemma pipeline's `fusionRules` stays an experiment (gemma only — maintainer
  2026-11-11; the details are decided later). Left:
  - Runs on Metal of the session A/B's other targets: `models/ew_chain` on the MOSS-Image DiT, `models/vae_rms_silu`
    on Wan's VAE, and the Gemma 4 target. On the anima VAE decode the M2 measured `models/vae_rms_silu` on 2026-11-17:
    it does not give the unfused plan's words there, and it runs there by the ruling of 2026-11-12, which the maintainer
    kept on 2026-11-17 ([known issues](known-issues.md)).
  - `models/vae_rms_silu` on Wan2.2's VAE encoder (its sites are planned, not measured).
  - Not decided: whether the runtime should bind borrowed weights for an external rule, which keeps `dit_skip22`'s 42
    gates and the tile-32 pair unfused today.
  - A public way to switch a built-in rule off for a measurement (today only the test-only `DISABLED_FUSION_RULES`).
    ADR 0147 decision 5 says no public switch replaces the removed fusion keys; whether this departs from it is not
    ruled.
- **Gemma 4 mobile QAT decode speed (maintainer 2026-10-30)**: 0.15.1 took K-97, K-48 step 1b and K-99; the integer GEMV
  (K-45, ADR [0140](decisions/0140-integer-gemv.md)) and the byte-plane lm_head (K-52, ADR
  [0141](decisions/0141-byte-plane-gemv.md)) are opt-in and declared by no preset. Left: their speed away from the Apple
  M2 (the RTX under Dawn, D3D12), the decision to declare them in a preset (ADR 0147 decision 3 (2)), K-48 step 1, K-98, and QAT
  E4B's parallel-GEMV rows, which are unmeasured copies (K-59). The filed comparison with regular E2B's int4 presets
  ended when they were removed on 2026-11-04 (ADR 0128), so the baseline has to be chosen again.
- **Regular E4B's MTP drafter (maintainer 2026-11-01)**: built on 2026-11-26 as the series
  `outputs/series/gemma4-e4b-drafter` (`google/gemma-4-E4B-it-assistant` at the pin of
  `gemma4.sources.REGULAR_DRAFTER_PINS`; its parity, two sha256 rows and
  `packages/e2e/tests/e2e_gemma4_e4b_drafter_test.ts`). Left:
  - the drafter goldens into the test-asset dataset, and the e2e rooted at the mirror: extend
    `e2e_gemma4_drafter_test.ts` to E4B;
  - the stale expectation of the series case in `e2e_gemma4_fusion_counts_test.ts` (`rmsNormAdd`; it fails under
    `KARUME_SERIES=1`);
  - an addendum to ADR [0096](decisions/0096-speculative-decoding.md), and the census rows;
  - `docs/limitations.md` and the comment of `tools/export-recipes/gemma4/distribution.py` still describe the E2B
    drafter only.
- **Vision on E2B / E4B** (later by the maintainer's ruling of 2026-11-07, and moved out of `next` on 2026-11-26:
  heavy work and not a priority; ADR [0144](decisions/0144-gemma4-12b-vision.md), Context: E2B and E4B have a real
  vision tower and causal attention, and need the product graph's input for image vectors but not the marking of which
  rows are one image). 12B's vision shipped with 0.18.0. 26B's vision goes with these two (the maintainer's ruling of
  2026-11-27: low priority, 12B's vision is enough for now).
- **Follow-ups of the Gemma 4 lines (filed 2026-11-04)**:
  - `tools/llm-baseline`: the mobile QAT profiles score with their checkpoint's own tokenizer, which may differ from the
    one `gemma4QatMobile.SOURCES` ships (the regular `-it` repositories' fixed tokenizer — 0.16.0 Changed). No scoring run since the schema 4 / 5 reader (local `inputs/`
    lacks some checkpoints).
  - Function calling and thinking (ADR 0084 addendum 2026-11-04): the `Pipeline.chat` one-shot entry takes no `tools` /
    `enableThinking` (only `chatPrompt` and `ChatSession` do); the parser's exact-integer check reads `JSON.parse`'s
    reviver `context.source`, not verified on Safari.
- **Remainder of the speed / memory wave (filed 2026-09-25; maintainer's ruling = split into two tiers, reference tier / practical tier; within-device determinism MUST hold in the practical tier too)**:
  The finished records of iterations 1 to 3 (contract and groundwork, B3 anima DiT residency, B4 irodori context K/V projection, H-35, K-70, E1 stage 1) are in the [archive](research/2026-10-10-backlog-archive-0.12.0-to-0.13.0.md).
  Candidates for the next iteration = wave 2 (DiT speed: B1 → the rest of B2 = perf-ledger F-6) / wave 3 (memory: rest of E1 → E2 → E5 → E4) / wave 4 (practical-tier kernels: the conv2d half of C2 = perf-ledger K-2 → D1 → the rest of D3 = perf-ledger K-95, K-57).
  The candidates come from `.claude/reviews/2026-09-25_perf-recon/SUMMARY.md` §9.3 (not tracked by git) and the perf-ledger section of 2026-09-26 (K-59 to K-69, L-20 to L-23).
  Rest of E1 (BiRefNet's f16 series — ADR [0113](decisions/0113-birefnet-weight-series.md)) = derivation of the Lucida f16 2048² synthetic tolerance (`LUCIDA_F16_2048_SYNTHETIC_TOLERANCE` in `packages/e2e/tests/e2e_birefnet_test.ts` is still a placeholder taken from the f32 series; the RTX 3080 Ti can run it) and phase 2 (the i8 plan + i8 series).
- **Remainder of geometry profiles (K-71 — ADR [0115](decisions/0115-geometry-profiles.md) / [0116](decisions/0116-geometry-profile-row-buckets.md) / [0117](decisions/0117-app-geometry-tuning.md)) (filed 2026-09-27 to 10-03)**:
  The finished records (registration of `nvidia-blackwell`, the 7 row-count buckets, integration into applications (ADR 0117, all 7 stages ✅), the Codex review follow-up, 4 small items) are in the [archive](research/2026-10-10-backlog-archive-0.12.0-to-0.13.0.md).
  ② Regenerating the families `apple-metal-3` carries over from its earlier table (gemm, attention, conv2d, i8a8-linear, i8a8-attention — they mix Chrome 153 and 154; its GEMV rows are from Chrome 157) from the sweeps of one Chrome version happens the next time a sweep is taken on M2, with the workbench's `geometry-sweep` entry (ruling 2026-10-02)
  ③ The Pixel 10a (Mali-G715) table is not registered; the re-run on the new version has not been done (research K-70 §15)
  ④ The `i8a8-linear` family of `apple-metal-3` (perf-ledger K-85, ADR [0115](decisions/0115-geometry-profiles.md) addendum decision 14): its buckets ≤ 256 and 257〜512 run the default geometry until a `full` sweep of that family alone is taken on an M2 (about 20,000 s; on hold) and derived with the table as `base`. The Apple adapters whose `description` Chrome leaves empty run the shared table `apple-metal-3-shared` (2026-11-23, ADR [0156](decisions/0156-shared-geometry-profile-tables.md)), and `apple-metal-3`'s match stays the M2's; that sweep also re-derives the shared table on both devices' full records (item 6 of "The move to maintained specs (ADR 0152)")
- **Remainder of the container-format wave (ADR [0108](decisions/0108-container-format.md)) = stages 4 to 6** (upstream intake of the anima transformer f16 / LoRA runtime A/B / new bit widths, Range fetching and so on —
  the staged-decomposition table of ADR 0108 is the source of truth for what is built and how it is accepted). The records of stages 0 to 3 and up to the 0.13.0 publication (2026-09-25) are in the [archive](research/2026-10-10-backlog-archive-0.12.0-to-0.13.0.md).
- **Remainder of the cross-model follow-up investigation (2026-09-10 to 11)**: the source of truth for the measurements and the unfinished parts is the [follow-up investigation](research/2026-09-10-codex-mtp-optimization.md#追加-llm-の実行と量子化別比較).
  The acceptance of Qwen3 / MiniCPM5 / E4B / gemma4-qat and the adoption records of K-25 to K-44 are in the [archive](research/2026-10-10-backlog-archive-0.12.0-to-0.13.0.md).
  Remaining = the cost study of sharing the gate/up input (perf-ledger K-50, whose step 0 measurement has not run); isolating the cause of the GPU Instance loss in Chrome;
  transfer reduction for general sampling (with temperature, penalty / bias, speculative) and a follow-up test on M2.
- **Continued verification of the 9/11 review** (investigation 2026-09-10, [follow-up record](research/2026-09-10-codex-mtp-optimization.md)):
  Decide whether `artifacts.staged_publication` allows several writers to the same final, and if needed design locking and recovery from interruption.
  The follow-up tests of the GPU edge-channel protection on M2 / browsers and whole-model performance measurement remain.
  Do not turn review suggestions into new kernels without verification.
- **Move `planBackingBudgetBytes` into the common options** (filed 2026-09-07 — consequence of ADR 0095): every family except gemma4 builds its
  Session options from the manifest's `session`, so there is no way to change the budget (the default applies). Add it the same way `onRetry` was
  unified into `FromPretrainedHubOptions`. At the same time, merge the budget range check duplicated in `estimate.ts` and `session-options-check.ts` into one function.
- **Anima: add `text+transformer` to the residency values (filed 2026-10-01, maintainer)**: today `transformer` keeps only the DiT Session across generate calls, and
  text_encoder / text_conditioner redo "read → upload → build the Session → tear down" every time (the default VRAM assumption is "one largest stage" —
  ADR [0112](decisions/0112-anima-transformer-residency.md)). The de facto practice in PyTorch / ONNX Runtime is "once loaded, resident until explicitly freed", and
  the maintainer's policy is "the API shape is explicit release; the default is resident as far as VRAM allows; demote automatically when it does not fit". Put the two text Sessions on the existing eviction
  state machine (trial allocation for the next stage → evict if it does not fit → retry). The default is unchanged. The gain depends on the environment (the slower the fetch, the larger the gain). Before starting, measure the VRAM peak including the resident part on M2 / Pixel.
- **Remaining test coverage (filed 2026-09-05)**: the copy branch in `#encodeTimedChunk` of `SubmitScheduler`
  (`packages/runtime/src/gpu/submit.ts`) is still untested.
- **Isolation experiment for `gpuTiming: true` on Metal through Deno's wgpu**: an A/B of which dominates, the number of query sets alive at once or the
  backlog of `destroy()`. The `--diagnostics` flag left with `examples/gemma4` in 0.15, so the run needs a small Deno script. The relevant section of [known-issues](known-issues.md) is the source of truth for steps ①② and the fix candidates.
  It needs real hardware, so the user runs it.
- **The remaining medium-priority item of the diff review's deferred table** (source of truth = `.claude/reviews/2026-09-03_7fc4ada/ROADMAP.md`
  — not tracked by git): W-G4-4 record the origin of the chunk limit in the provenance field `sym_max` and have dist compare it (**rides along with the next Gemma 4 re-export**).
- **Peak VRAM column on the model card (filed 2026-09-04)**: `karume dist` calls the TS-side estimate
  (the `prepareContainer(...).estimate()` family) when generating the card and adds a peak VRAM column to the quant table. Today's
  card shows only the stored bytes, so readers cannot judge whether the model runs on their GPU.
- Follow-up test of the RAM peak of the HF path in Chrome (measured on the Deno side —
  [research 2026-09-24](research/2026-09-24-part-length-ram-peak.md)).
- Collecting performance information from users' environments: a feature in the TS packages that collects it, and the
  results of users running a sample collection on several environments (**filed only** — the items collected, the
  location and the opt-in form are not designed; the per-run JSON records of `apps/workbench` and `apps/playground` are
  the nearest existing pieces).
- **Follow-ups of accepting ADRs 0127 / 0128 / 0129 / 0131 (filed 2026-10-29, the maintainer's ruling 34 a — each ADR's addendum of
  2026-10-29)**.
  - Geometry sweep identity check for a bf16-stored linear at M > 1 (ADR 0131 open point 2, low priority; the GEMV sweep
    measures bf16 already, the GEMM sweep's `linear` cases do not).
  - Move the Node read-strategy default into `@hdae/fetch-cache` (ADR 0127 open point, after 0.15); hub's probe in
    `packages/hub/src/sources/hf.ts` can then go.
  - Deno's resource / op sanitizers have no replacement under Vitest (ADRs 0127 / [0129](decisions/0129-test-layout-and-lanes.md) open
    point 5): record the loss in [limitations](limitations.md); file a GPU resource-leak check only if a leak shows up.
  - The order in which the rest of the removed 0.14.0 tools and examples (v0.14.0 tag) come back as browser apps (ADR
    0127 decision 5; a measurement or check is an `apps/workbench` entry and a model page an `apps/playground` page —
    [spec/workbench.md](spec/workbench.md)): the tools `anima-residency`, `birefnet-ab`, `flag-bench`, `fusion-hints`,
    `llm-speed`, `mtp-bench`, `opbench`, `ram-peak` and `wan-seams`. `fusion-hints`' search itself is back as the fusion candidate search of
    `packages/e2e` (`tests/helpers/fusion-candidates.ts`, and the opt-in report `KARUME_FUSION_CANDIDATES=<dir>` of
    `e2e_fusion_candidates_report_test.ts`); only its entry is still to come.
  - Move the kept optional asset cases (`gemma4_config`, `gemma4_tokenizer`, `gemma4_chat`, `wan_pipeline`, `census_table` in
    `packages/models/tests`) into `packages/e2e` (ADR 0129 decision 1).
  - Small doc edits: `packages/e2e/README.md` names `outputs/series/` but not `outputs/test-assets/` (ADR
    [0139](decisions/0139-tests-on-distributions-and-test-assets.md)), where the goldens now live; ADR 0120 points at
    `WAN_DEFAULT_QUANT` in `tools/export-recipes/wan/distribution.py` (with a line number) for Wan2.1's practical
    preset `f16+dit8-a8-attn8-s16`, but that constant left with the Wan2.1 distribution (`491d0a8a`) and the file's
    default is now Wan2.2's `WAN22_DEFAULT_QUANT` (`i8-a8-attn8-online-conv8`), so the pointer leads nowhere — an
    addendum that says so (an ADR is not edited to follow the code).
- **Bundle-size remainders after the models barrel fix (filed 2026-11-04 — ADR [0037](decisions/0037-karume-monorepo.md) §4 addendum)**:
  - A bare import of the `@karume/runtime` barrel still keeps a large bundle under Rolldown (not investigated — the size is in the ADR).
  - esbuild still keeps part of the `@karume/models` barrel that Rolldown drops.
  - `KARUME_SOURCES`'s type (`packages/models/src/sources.ts`) is spelled by hand next to the pure-annotated build, so a
    family table added to one and not the other goes unnoticed by the type check — derive one from the other.
  - `@hdae/yomi` is a dependency of `@karume/models` that only tests use.

- **MOSS-Image (the subpath `@karume/models/moss`, published on Hugging Face as `hdae/karume-moss-image` with 0.15.1 — ADRs [0138](decisions/0138-moss-image-dit-vae.md) and [0137](decisions/0137-qwen3_5-text-encoder.md), accepted)**: what remains is other GPUs' sha rows (this family's rows exist for `node-nvidia-geforce-rtx-3080-ti` only — ADR 0106) and the text encoder at T = 4,096 (ADR 0137 open point 2). Its speed candidates are perf-ledger F-10 to F-12.

- **gemma4 prefill in w4a8 (perf-ledger K-60, maintainer 2026-10-17 "in the backlog")**: design that keeps decode on the M=1 GEMV and puts only prefill (chunks of M=768) on `linearCompute: "a8"` × i4 (switching by M). Since 2026-11-28 `linearCompute: "a8"` is accepted on Gemma's graphs and reaches its Sessions, but it moves every M: today's a8 falls to the GEMM skeleton even at M=1 and is several times slower than the GEMV ([research 2026-09-19](research/2026-09-19-qat-speed-recon.md); perf-ledger K-60), so accepting it is not enough.

- **Root fix for the rows that collapse under umT5's a8 (perf-ledger K-81, filed 2026-10-18, maintainer: "root fix first, not even opt-in")**: per-token int8 crushes the remaining components in the rows of function words (spaces, commas, articles, suffixes) ([research 2026-10-18](research/2026-10-18-a8-umt5-sbv2.md) §6; the main cause is token-specific outliers in the input of the FFN exit `wo`; mixing a8 per linear or layer does not remove it). Candidate = per-row mixing (only rows whose crest exceeds a threshold take the f32 path — row routing in the runtime's `linear-i8a8`). An equivalent transform on the export side only helps fixed channels. Once this is closed, re-evaluate umt5's `i8-a8` (the adoption line and the work needed are in K-81).

- **Execution form with f16 activations (w16a16) (filed 2026-10-11, maintainer: "will do it next time")**: today the runtime can store weights in f16 or bf16, and `linearCompute` / `attentionCompute: "f16"` drop only the kernels' shared tiles to f16 (ADR 0028); the activations between ops stay f32 (ADR 0006 rejected f16 activations). The value is the intermediate memory, which pays off where intermediate tensors take most of the VRAM, as in BiRefNet's 2048² (ADR 0113). It requires `shader-f16`. Bit-exact agreement with upstream w16a16 is not expected (the kernels differ — handled at the numeric level of the ADR 0005 addendum of 2026-10-11). Preliminary research: [research 2026-08-04](research/2026-08-04-intermediate-f16-design.md).

- **Decouple the test helpers results.ts / reference.ts from GPU discovery (filed 2026-10-11, Codex deep review R8-008, maintainer's ruling = file only)**:
  `ENVIRONMENT` in `packages/runtime/tests/helpers/environment.ts` is fixed by calling `requestAdapter()` at module evaluation.
  `helpers/results.ts` and `helpers/reference.ts` import it as a value. So `results_writer_test.ts` / `reference_fixture_test.ts`, which say
  "no real GPU needed", also search for an adapter at import time. They do not take a device, and on a machine without an adapter
  the value stays null and they proceed, so the tests do not fail. The only real cost is the `requestAdapter` call. Both functions already take `options.environment`.
  What remains is that the value import of `ENVIRONMENT` runs at module evaluation. Lazy acquisition does not fix it — `openReferences`
  reads the environment key synchronously when tests are registered, and `openResults` is also a synchronous API. The fix would split the two into "a body that takes the environment as an argument" and
  "a thin wrapper that binds the default `ENVIRONMENT`", and point only the CPU tests at the body (the GPU tests' callers do not change).
  After the fix, confirm that with `navigator.gpu` undefined, importing the two tests does not call `requestAdapter`.
  A draft of this split (bodies `results-core.ts` / `reference-core.ts` and a gate test) was made on 2026-11-04 outside
  the approved scope and kept as a local patch, not applied: `.claude/reviews/2026-11-04_overnight/decouple-results-reference.patch`.
- **Out-of-scope remainder of the Codex deep-review fix wave (filed 2026-10-11)**: of the observations that the fix wave's implementers and reviewers recorded as out of scope,
  those not in backlog / known-issues and confirmed still present on main on 2026-10-11 (one per line; the IDs in parentheses are
  findings in `.claude/reviews/2026-10-04_de127de1/` (not tracked by git)). The order of work is undecided.
  - Anima's per-stage estimate (review of ruling 6): `stageNeed` in `packages/models/src/anima/pipeline.ts` estimates the text and VAE stages with no attention knobs, and `withStage` opens those Sessions with `{}`; the two agree only because both default to f32 (the preset's knobs apply to the DiT alone). Candidate: one shared constant for the non-DiT stage options, used by both. Passing the preset's `attentionCompute` / `attentionScoreStorage` there would count a form those Sessions do not run.
  - Output extent of unbatched GEMM params (filed 2026-11-04): `linearParams` (and the GEMV / i8a8 params that share `gemmParams`) do not check the output `m·n` against u32 (matmul and bmm do). `codegen_wgsl_test` pins `[65, 268435455, 16]` as accepted for linear, so that case needs a ruling first.
  - Batch-multiplied flat indices of fused attention params (filed 2026-11-04): `attentionQkParams` / `attentionPvParams` and their i8a8 variants do not receive the batch (B·H on `wid.z`), so `B·H·M·K` and the like are not checked against u32.
  - deform_conv2d i32 coordinates (filed 2026-11-04): the WGSL computes `i32(oy) − i32(dims.padding_h)`, and neither the params (padding is checked only as u32, with no `assertConvAxisExtent` equivalent) nor the contract layer (the attr is a safe integer ≥ 0, the shape only requires an output length ≥ 1) bounds it.
  - The post-acquisition GPU check `assertAcquiredGpuCapabilities` (`packages/models/src/session/gpu-features.ts`, filed 2026-11-04) is not used by moss (`src/moss/pipeline.ts`), the umT5 encoder (`src/umt5/encoder.ts`) or Gemma (`src/gemma/pipeline.ts`), nor by the shared-GPU admission sites of the families; they still write the features + limits checks by hand.
  - PLE index schema check in Python (filed 2026-11-04): `read_ple_index` in `tools/exporter/src/karume/migrate.py` tests `schema in (1, 2)`, so `true` and `1.0` / `2.0` pass (Python's `True == 1`); align it with `packages/models/src/gemma/ple-index.ts` (reject bool first, as `_require_version` in `container.py` does).
  - `packages/models/tests/helpers/moss-dit.ts` keeps its own `readBuffer` / `viewOf` / `floatsOf` (the contract of `helpers/safetensors.ts`); fold it in (importers: `e2e_moss_ab_test.ts`, `e2e_moss_dit_test.ts`, `e2e_moss_generate_test.ts`, `moss_sampler_test.ts`, `moss_dit_host_test.ts`, `helpers/moss-text.ts`, `helpers/moss-vae.ts`) (filed 2026-11-04).
  - A vacuous negative assertion (filed 2026-11-04): `packages/runtime/tests/estimate_test.ts` asserts that the estimate's notes do not include a phrase the estimate never prints (already so before the ADR 0130 translation — the notes were translated in 2-9), so it cannot fail. Pin the phrase the real notes would print instead.
  - Backing difference between runtimes: the cause of the different DiT backing between Deno and Chrome for Wan2.2's 121 frames with the preset `f16+dit8-a8-attn8-s16` (ADR 0124, "Alternatives not taken"; material in [research 2026-10-11](research/2026-10-11-row-block-budget-stage-4b.md)) is not investigated, and Node + Dawn, the development runtime since 0.15, has not been compared. The candidate explanations recorded then are the geometry profile (Deno ran on `default`) and `maxBufferSize` (how regions are split).
  - f32 overflow of SBV2's `z_p`: even when `noiseScale` is finite in double precision, `buildZp` in `packages/models/src/sbv2/host/latent.ts` puts products above the f32 maximum (for example `noiseScale = 1e39`) into a `Float32Array`, turning them into ±Inf, and passes them to the voice graph as they are (the same hole as the `z_noise` check; the GPU outputs `m_p` / `logs_p` are mixed in, so a design for which error type is thrown is needed).
  - The copy of the repository name rule in models: `REPO_SEGMENT_RE` / `assertRepoSpelling` in `packages/models/src/hub/repo-ref.ts` hold a copy of the same rule as hub's `isRepoName` (`packages/hub/src/manifest.ts`) — making it one requires exporting the predicate from hub's mod.ts (an addition to the public API).
  - Length 0 in the CPU reference's `allclose`: `packages/runtime/src/reference/allclose.ts` returns `pass: true` for two length-0 inputs — whether to allow empty input or throw has not been ruled on, and `packages/runtime/tests/reference_ops_test.ts` pins only the currently observed value (review L-R3-4).
  - Writes to pad rows in state attention: the variants in `packages/runtime/src/kernels/state-attention.ts` and `state-attention-stats-pv.ts` each write the same guard separately — a candidate for one shared WGSL fragment (today a static test pins the form of all variants, so a recurring mismatch would be detected).
  - Bilinear interpolation weights: unlike torch's `guard_index_and_lambda`, λ in `packages/runtime/src/kernels/upsample-bilinear2d.ts` is not clamped to [0, 1], so only for shapes where one axis exceeds 2^24 and the source coordinate goes past the edge might the end points not be exact (not reproduced; out-of-range index reads are blocked).
  - Type arguments of DataView / ArrayBufferView (outside the lint rule `karume/typed-array-buffer`): since TS 5.7, `DataView` and `ArrayBufferView` also take a buffer type argument like TypedArray, and omitting it gives the default `ArrayBufferLike`. src still has 4 bare `DataView` type annotations (`packages/runtime/src/gpu/attention-dp4a-canary.ts`, `packages/runtime/src/format/container/header.ts` and 2 in `packages/models/src/audio/wav.ts` — `ArrayBufferView` has 0) — whether to add it to the rule's set of names is a separate ruling.
  - hub: decide whether the form where one manifest puts the same path with the same sha256 at different revisions of the same cross-repository target (two references,
    one cache entity — the hub cache inventory section of [limitations](limitations.md)) is reworked to match by entity key
    (recommendation a of Codex deep review R4-001), or rejected at parse.
  - hub: rejecting a cross-repository reference that points at its own repository applies only to the parse in `loadManifest` from HF. The distribution gate
    (`distribution_gate_test`) and `local-dist-server` (now in `packages/test-support`) use the public
    `parseManifest(text)`, so a manifest that passed on the local mirror can first fail after it is uploaded to HF (`karume dist` already rejects it —
    ADR [0038](decisions/0038-manifest-v1.md) §7 addendum 2026-10-28). Open: whether the gate checks with the destination repository name too, for a mirror the exporter did not build.
- **Merge the duplicated helpers of Wan2.2's T2V / I2V end-to-end pipeline e2e tests (filed 2026-10-10, maintainer's ruling = later)**: `e2e_wan_ti2v_pipeline_test.ts` (T2V) and
  `e2e_wan_ti2v_i2v_pipeline_test.ts` (I2V — ADR 0121 stage 9b) each hold the same small utilities — fixture loading (`readFixture`), difference computation and formatting (`difference` /
  `formatDifference`), bit equality (`bitsEqual`), RGB extraction (`rgbBytes`), counting non-finite values (`countNonFinite`), prompt resolution (`textOf`), band derivation
  (`bandOf` / `roundUpTwoDigits`), formatting of observations (`observe` / `formatObserved`). Move them into `helpers/`. After the move, confirm on the GPU that both bands and sha rows are unchanged
  (the same procedure as when stage 7's A/B check was moved into `helpers/wan-ab-gate.ts`).
- **Return Wan2.2's 121-frame self A/B check to the default lane — dealing with the duration of the full verify (filed
  2026-10-09, maintainer's ruling = later)**: ADR 0121 stage 7's self A/B check is held at two points, 33 frames and 121
  frames (the same "default and longest" rule as Wan2.1 — attention's 8-bit error grows with row length). Putting the
  121-frame part in the default lane would lengthen the full verify, so it is opt-in for now (`KARUME_WAN_TI2V_121F=1`),
  and collapse on long rows is caught only when the opt-in is run. Measures (shortening the duration, changing where it
  lives) are to be considered separately.
- **In-flight submit bound for enqueue in browsers (filed 2026-10-07, maintainer's ruling = later)**: ADR 0123 put the bound on run only
  (if enqueue waits, the call order against another Session's enqueue breaks). To bound enqueue as well, first add a mechanism that runs the bodies of the enqueues in a batch one at a time
  in acceptance order (a per-batch FIFO), then wait at the end. The same mechanism also closes the existing case where the first enqueue (a body with a derivation `await`) can be
  overtaken by a later enqueue of another Session. When to start: when running long batches (video VAE, generation loops) in Chrome
  shows congestion in submission or device lost. There is no actual failure so far (the 121-frame VAE, about 20,000 submits, also completed).

- **Two anima parts read as fragmented in the upload check (filed 2026-09-24; ruling 2026-09-24 = publish as is and act after measuring the real download speed)**: in the fragmentation table of `tools/release/hf-upload.zsh`, part 3 of `text_conditioner` in `anima-turbo-v1.1` and `anima-v1.0` (byte-identical to each other, different from the same part of the other 3 variants) and `shared/text_conditioner/model.bf16-00003` stay below the 10 MiB/term guideline (the [research](research/2026-08-09-xet-fragmentation.md)). The 0.15.0 re-upload did not clear them: the cause is sharing between byte-identical or near-identical parts inside the repository, not cross-repository reuse. Repositories with a published pin do not use delete → recreate (runbook §2 MUST NOT), so decide whether to accept it once the real download speed has been measured (not measured yet), or find another remedy.

- **Revisit the structure of the manifest (`karume.json`) — make optimization flags and presets easier to handle (filed by the maintainer 2026-10-06)**: today the bundle of execution knobs
  is held in the single `session` of a quant preset, and the preset name doubles as the bundle's name (ADR [0074](decisions/0074-quant-seat-naming.md) /
  [0147](decisions/0147-numerics-and-kernel-adoption.md) / [0111](decisions/0111-session-options-composition.md)).
  We want a form in which optimization flags and presets (bundles) are easier to handle. What belongs where (storage dtype, execution knobs, bundles, per-component declarations and so on)
  is to be sorted out later. The material is the open points of the inventory of how fast paths are expressed (2026-10-06, `.claude/reviews/2026-10-06_fast-path-inventory/`, not tracked by git)
  — there is no per-component session (the fast paths of the VAE / text encoder cannot be declared), the keys of new kernel variants, and whether changing a bundle
  changes an existing preset or creates a new one. **Work starts later** (maintainer 2026-10-06 — Wan2.2's optimization proceeds within today's `session`).
- **Candidate for bringing HTTP Range fetching (ADR 0108 stage 6) forward (filed 2026-09-24; not decided yet)**: the
  condition for bringing it forward in ADR [0109](decisions/0109-manifest-v5-container.md) decision 7 is "in the RAM
  peak harness of stage 2, the cold peak exceeds 'part length + overlap'". Stage 3e removed the duplicated holding, but
  the cold peak of the scan type (Deno and Node via HF, the fetch layer's `stream` strategy) still exceeds part length +
  the largest block. The condition formally still holds ([research record](research/2026-09-24-part-length-ram-peak.md)
  item 7, ADR 0108 addendum 5). Browsers (Blob = seek) and local sources are not affected. Its motivation differs from
  that of parked "hub Range parallel + prefetch" (a fragmentation measure).
- **With an unverified source (local), host PLE row reads apply sha256 to the whole block every time (filed 2026-09-24)**:
  host PLE reopens the reader for every row read, so with an unverified source one row read costs a whole block read and
  sha256 every time (28 × 32 MiB per run). The longer gemma4 run on M2 in stage 3e has been attributed to this and to the cost of memory allocation
  ([research record](research/2026-09-24-prerelease-gpu-measurements.md) item 1). The fix is either for the opened container to
  remember the verified blocks and do range reads from the second time on (a verified cache), or to digest each block only once.
  Deciding in an ADR how to handle a local file being replaced during reading (TOCTOU) comes first.
- **Fence count of PLE's in-memory container (filed 2026-09-24)**: the PLE of the GPU-resident preset hands one piece = one part to
  the in-memory container, so Session construction raises one fence per piece
  (the part split in `packages/runtime/src/format/container/memory.ts`). Bundling pieces into parts cuts the fences and
  PLE construction a little at a temporary cost in VRAM during construction (QAT E2B / E4B —
  [research record](research/2026-09-24-prerelease-gpu-measurements.md) item 2). **Ruling 2026-09-24 = do not bundle for now**
  (re-confirmed in the pre-release review of 0.13.0; the implementation size is the conclusion of item 2 of the research record).
  Alternative (filed 2026-09-25, not started): without bundling, let the fences run **one ahead** (start supplying the next piece before the previous fence completes).
  Staging then holds two parts alive at once, so running ahead is allowed only when the total bytes are within the limit (ADR 0108 decision 9:
  "limited by both count and total bytes"). With 256 MiB weight parts this would be +256 MiB, more than the +192 MiB of the bundling option, so
  the target is only the PLE preset (32 MiB pieces). Kill: PLE construction improves by less than 0.3 s (the adoption of the candidate is judged together with L-16 in [perf-ledger](perf-ledger.md)).
- **The `gemma4_qat` fixture tests are skipped wholesale in CI (filed 2026-09-25)**: `series_fixture.py` and
  `test_fixed.py` under `tools/export-recipes/gemma4_qat/tests/` have a module-level
  `pytest.importorskip("transformers")`, and `transformers` exists only in the `gemma4-qat` group, so in CI's recipes
  job, which runs with the default sync, `test_audit.py`, `test_fixed.py` and `test_plan.py` are skipped at collection.
  To decide: a) stub `transformers` and keep 1 to 2 upstream comparisons (mind `isinstance(QuantizedEmbedding)` in
  `checkpoint.py`), or b) add `--group gemma4-qat` to CI (a trade between CI time and the strength of the upstream
  comparison).

- **Leftovers of the code-quality wave (filed 2026-09-22 — source: the same wave in the
  [archived completed section](research/2026-09-22-backlog-archive-0.5.0-to-0.12.0.md) (after the 0.12.0 release))**:
  - Where to put the four functions of `packages/models/src/gemma/pipeline.ts` tied to `gemma.PipelineOptions`
    (`resolveGemma4PleResidency` / `buildGemma4Program` take it, `assertSpeculative` takes its `speculative` field;
    `speculativeSetup` no longer depends on the type, so it may not belong in the move) (creating `pipeline-options.ts`
    was postponed by the ruling of 2026-09-21).
  - sbv2's check of the Unicode range tables (`parseRanges` in `sbv2/text/asset.ts`) differs in wording and stays separate from the shared `parseCodeRanges` in `text/code-ranges.ts`.
  - Splitting `reference/ops.ts` and `ops/shapes.ts` (info — no mutable state and no cycles, zero real harm).

- **Remainder of decode speed (moved from now on 2026-09-20)**: small items K-48 stage 1 (rms_norm→SRQ fusion) / K-49
  (slice aliasing) / K-50 (k+v concatenated GEMV), K-46 (int8 KV — a memory item). Revival condition: when decode speed
  becomes the topic again (re-measure the TTFT attribution of research 2026-09-19 §15.2 first — "the prefill arena path"
  is not in hit runs, as corrected in the addendum of 2026-09-25). The adoption of candidates and the kill criteria are
  in [perf-ledger](perf-ledger.md), the attribution in [research 2026-09-19](research/2026-09-19-qat-speed-recon.md).

- **Host side of a Gemma 4 decode token (2026-11-18)**: H-31 and H-32 are built, and H-29 is measured and not adopted
  ([perf-ledger](perf-ledger.md)). Left: the browser measurements (H-31 by the decode bench's `no-signal` switch; H-32
  has no whole-row arm in the bench, because the key that turns the selection off is test-only; H-29's ramp was not
  measured there), E4B and 12B after the changes, the measurement of K-49, and the sampler without a top-k (H-45). The
  numbers are in [research 2026-11-18](research/2026-11-18-decode-host.md).

- **Ruling on the contracts that block large in-layer fusion (filed 2026-09-19)**: part of the dispatch gap to WebML is
  blocked jointly by `windowTouchesState` MUST (ADR 0067) and the single-output MUST of fused steps
  (`windowIsSingleOutput`, ADR 0068 addendum 1). The third blocker, the atomic last-arriver merge, is now a MUST NOT of
  ADR 0147 decision 11. The individual candidates (attention→SRQ, residual add→SRQ, attention in 1 dispatch, Q/K/V with 3
  outputs) were all closed by refutation, so a design ruling on whether to relax the contracts comes first
  ([research](research/2026-09-19-qat-speed-recon.md) §9.1). Do not file in-layer fusion candidates before the ruling.
- **Remaining items of the video-generation foundation (investigation 2026-09-10; ADRs [0118](decisions/0118-wan21-video-generation.md) /
  [0119](decisions/0119-wan-umt5-gpu-text-encoder.md) / [0120](decisions/0120-wan-dit-w8a8-seat.md))**:
  - MiniMax H3 (the maintainer's final goal, 2026-10-02): H3 stays at a structural study + per-component candidates
    ([research](research/2026-10-02-video-gen-recon.md) — the size, the offload premise and the licence reading are
    there); there is no browser WebGPU case.
  - Wan small items (filed 2026-10-03, diff review of the ADR 0118 wave — the IDs in parentheses are items of `.claude/reviews/2026-10-03_diff-review-wan/` and `2026-10-03_codex-review-wan/` (not tracked by git)):
    ① measuring the GPU time per submit with the submit layout of normal execution (M8) (the "1 submit ≤ 1 s" check and its recorded values come from timing mode (`gpuTiming`, 1 dispatch = 1 pass), and the chunk boundaries after backing can differ from normal execution — ADR 0118 stage 8 result "scope of the submit check"; needs a GPU)
    ③ a fourth case in golden `conv3d_block` that exercises the v4 and m-tile 64 variants (F4) (the current 3 cases are Wout 5 / 5 / 6 and Cout 6 / 3 / 2 and hit only the scalar variant and m 32. v4 and m 64 are exercised only by the GPU parity tests; needs golden regeneration and confirmation on the GPU)
    ⑥ the note separator " / " in results.json collides with " / " inside labels (TG-18) (labels in general, such as `formatNormalized`; no consumer splits it today; a fix would go on the separator side)
    ⑦ narrow the entity-candidate check of `prompt_clean` into an exact check that "rejects only when the string actually changes", using the name table (Python's `html.entities.html5`, 2,231 names) (accepting sequences that do not form an entity, such as `R&D` — ADR 0119 ruling 2026-10-03, maintainer: "a workaround if it can be avoided"; once someone asks for it).
- **Remaining small items of the Wan2.2 acceptance (ADR [0121](decisions/0121-wan22-ti2v-5b.md))**:
  **Adjacent small items of stage 9 (filed 2026-10-10, review)**:
  (a) the distribution assembly (`tools/export-recipes/wan/distribution.py`) does not check the input/output contract of the VAE encoder's 3 containers (input names, symbols, the shape chain pre → attn → post) (the decoder's 2 containers have the pair check `assert_vae_chunk_pair` — a series with only one of them rebuilt passes assembly and is first rejected at admission in the user's `fromPretrained`; filed 2026-10-10, review G4-01, a candidate for the fix wave)
  **Adjacent small items of stages 5 / 6 (filed 2026-10-05)**:
  (a) the tile reference reader and helper functions are duplicated across the Wan VAE e2e tests (`readTileFixture` and `planMeta` in `e2e_wan_ti2v_vae_tiles_test.ts` and `e2e_wan_ti2v_vae_tile32_test.ts`; `poisonFrames` in those two and `e2e_wan_ti2v_vae_a8_test.ts`; `roundUpTwoDigits` — see (d)) → into a shared test helper
  (b) helpers such as the recipe's `_peak_rss_gib` are duplicated in `tools/export-recipes/wan/` (`text_embeds.py`, `vae_tiling.py`, `ti2v_few_step_ref.py`, `export_vae.py`, `export_vae_encoder.py`) → into `_shared`
  (c) the existing 5 DiT inputs have no dtype check (only the 2 inputs added for 2.2 check the dtype)
  (d) rounding up to 2 significant digits can round one unit too high because of floating-point error. `e2e_wan_ti2v_pipeline_test.ts` and `e2e_wan_ti2v_i2v_pipeline_test.ts` are fixed by inserting `toPrecision(12)`. Still without it: `roundUpTwoDigits` in `e2e_wan_ti2v_vae_tiles_test.ts`, `e2e_wan_ti2v_vae_tile32_test.ts` and `e2e_wan_ti2v_vae_encoder_test.ts`, and the same expression inline in `bandCandidate` of `e2e_wan_ti2v_dit_test.ts`, in `e2e_wan_umt5_test.ts`, `e2e_moss_generate_test.ts` and `e2e_moss_dit_test.ts` (can be fixed together when moving into the shared test helper of (a))
  (g) there is no host test combining the admission of the gpu path (`admitWanText`) with the 48 ch, 7-input DiT (stage 6 results)
  (i) `planWanRequest` checks only the element count of the injected `latents`, not the shape (stage 6 results)
  **Adjacent small items of stage 4 (filed 2026-10-05, deferred in review)**:
  (a) move `filePresent` into a neutral test helper (today the VAE helper `packages/models/tests/helpers/wan-ti2v-vae.ts` imports it from the DiT helper `wan-ti2v-dit.ts` in the same directory — the VAE tests depend on importing the DiT helper)
  (b) make the drop-cache fault injection of the shared helper `packages/models/tests/helpers/wan-vae-chunk-loop.ts` assert that the named cache exists in the graph (with a missing name it silently injects no fault — run the 2.2 lane)
  (c) a closed form of DupUp3D (put up0 / up1 on the fused upsample2x) — perf-ledger K-77
  **Adjacent small items of stage 3 (filed 2026-10-04, proposals)**:
  (b) add a paragraph "how to swap it into Wan" to the model card of the experimental mirror (the fine-tuned umT5)
  (c) add a check that compares the model card of the local distribution mirror with the card the recipe draws today (to find missed rebuilds)
  (d) make Wan's text stage check the `session` declared by the umT5 preset instead of silently ignoring it (same root as the component replacement item in known-issues)
  **To add later (filed 2026-10-04, maintainer)**: (a) a TI2V-5B preset with a non-quantized DiT — we want the weights
  ready even if it does not run on the development machine. The maintainer's request named f16; under ADR 0128 decision
  4 the original-weights preset of this upstream is F32 (best effort, opt-in), so settle which one is meant first. The
  RAM premise of the original material is gone with the current machine (ADR 0121 decision 2 and ruling 2). Whether
  checks and sha rows fit on the current GPU has not been measured.
  **Related**: the 2 items of ADR [0122](decisions/0122-umt5-upstream-and-compatible-encoders.md) "Open points" (the ruling on publishing third-party compatible components,
  agreement of graph descriptors across versions).
  **umT5 / Wan2.2 small items (filed 2026-10-04)**: (a) the original's index (`pytorch_model.bin.index.json`) and `config.json` are not pinned by sha256 (if the index disagrees with the actual files,
  it fails with a bare `KeyError` — there is no path by which values get swapped; ADR 0122 addendum "stage a results") (b) umT5's `write --check` opens a temporary directory inside the series
  (`.check-*`) — it remains if the process is killed (c) loading `ContainerDitWeights` (the layer-sequential entry point that reads the DiT weights from the container) takes 25 s per forward.
- **irodori adaLN i8 A/B on the shipping rig (filed 2026-08-24)**: whether adaLN i8, which helped in the sim, also improves
  the reading on the shipping rig is unverified ([research 2026-08-24](research/2026-08-24-gptq-expansion-quality.md) §1 /
  §2 — the cost and the sim → shipping transfer limit). Revival = dissatisfaction with the quality of the `i8+dit4` preset (formerly `w4`), or real demand for size optimization.
- **Bring measure_quant's distribution estimate up to J-5b** (found during J-3, 2026-08-22): sbv2's
  `project_distribution` still rests on the pre-J-5b premise "only linear weight slots; conv / embedding i4 has neither a storage form
  nor an execution path" (in fact shipped — ADR 0069 addenda 6/7). Harmless for relative
  comparison, but the estimate is too low and the docstring is stale. Update the target set and the description in one item.
- **Continuing model expansion**: Kokoro-82M (waiting for the ruling to add `lstm_scan` (ADR 0056 decision 8 — its
  three outputs are the open conflict there) and an exporter handler for it; the exporter already wires `getitem` to the
  outputs of a multi-output op with a handler (ADR 0068 addendum 11, 2026-11-08), and node-level multiple outputs were
  allowed by ADR 0068), MobileSAM / SAM 2 (conv_transpose2d), DA-V2 variable resolution (upsample_bicubic2d). The latter
  two need ops outside the vocabulary. The point-in-time record of the candidate survey is
  [recon-2](research/2026-08-14-model-expansion-recon-2.md).
- **Performance candidates**: the 🚧 rows of [perf-ledger](perf-ledger.md) are the source of truth for filing, adoption and order.
- **EmbeddingGemma 2 — what its first publication left** (`google/embeddinggemma-2`, Apache-2.0; the family
  `embeddinggemma`, lane `models:embeddinggemma2`; published in 0.24.0 as `karume-embeddinggemma-2` with text, image
  and audio input and the presets `bf16` (default) and `i8`). What is built is in the family's README
  (`packages/models/src/embeddinggemma/README.md`), the recipe's README (`tools/export-recipes/embeddinggemma2/README.md`),
  ADR [0155](decisions/0155-attention-band.md), [limitations](limitations.md) and the research records of 2026-11-22 and
  2026-11-23. Left, unordered:
  - Skipping the attention work outside the band (①QK and ③PV still compute every `T × T` score; each row sees at most
    1,025 keys) — [perf-ledger](perf-ledger.md) K-114, not measured.
  - Batch and key padding, through a valid-key range the score kernel checks beside the band, for both models; first
    measure what batch would buy (throughput against one text per call).
  - Video input: an array of frames through the same vision tower; the frame type (`VideoFrame` or `ImageBitmap`) is
    decided then (the maintainer's ruling of 2026-11-21).
  - Open couplings, not built: (a) a manifest whose `pipelineConfig.vision.softTokenBudget` is below the traced range is
    admitted — the reader takes 70 or 140, the tower was traced and checked for n in 139 to 280 only (the IR records no
    symbol range to check against), so such a hand-made manifest runs the tower at counts no golden covers (560 and
    1120 are refused by the position extent check; the distribution writes 280); (b) the vision tower's Session takes
    the text preset's session options and GPU features, and the dist recipe folds the tower's demand into every
    preset's `requiredLimits` — both presets have an empty session and the tower's largest tensor is about 15.7 MB, so
    nothing changes today, but a preset with a knob screened for the text tower alone would apply it to the bf16 tower
    unscreened, and a text-only pipeline inherits the tower's limits.
  - Browser checks of the Playground page `/embeddinggemma`: Cancel, the downloads, GPU timing, a row over the limit,
    the token count, and the image and audio rows (the maintainer's run in Chrome on an Apple M2 on 2026-11-22 covered
    three text rows at 768 and 256 dimensions and the refusal of a row holding the image placeholder).
  - Not chosen: the towers' runs in `onRunDiagnostics` (reported for the text graph only); other soft-token budgets
    (they would need longer position tables); a resampler or decoder in the library (the caller resamples today); audio
    longer than 30 s (upstream truncates; splitting is the caller's); an upstream-bit audio front end (numpy's complex64
    FFT is not copied — one ulp).
  - Not built, by the maintainer's choice of 2026-11-22: the activation-int8 preset `i8-a8` and every 4-bit preset
    ([research 2026-11-22](research/2026-11-22-embeddinggemma2-quant-screen.md)).
  - Measured values with no other record yet (to move into a research record): the soft-row inputs of the text graph
    cost a `bf16` text call nothing measurable at 16 tokens (fastest visit 12.8 → 12.8 / 13.0 ms) and about 2 ms at
    2,048 (114.9 → 117.2 / 117.4 ms; the workbench's `embeddinggemma-preset-ab` on the RTX 3080 Ti under Node,
    31 rounds, two runs after, 2026-11-22).
- **Practice of benchmarking against ORT Web** (maintainer ruling 2026-08-16): measure models supported by both
  regularly, and investigate whether we are too slow and where the bottleneck is. **It has run for gemma4 only**, and
  the record is [research 2026-09-12](research/2026-09-12-webml-browser-speed.md). Its harness was removed in 0.15 and
  no ORT comparison harness exists today (the workbench's `gemma4-bench` entry compares Karume's own arms), so resuming needs
  one as a browser application (ADR 0127). Remaining target =
  **KokoroTTS** (corrected 2026-08-16 — the original Irodori was a typo. Kokoro runs on the Transformers stack, so
  it is easy to compare; requires Kokoro-82M support on the karume side = the model expansion candidate above, waiting
  for LSTM multi-output). In future, widen it into a comparison matrix that includes browser ONNX + native PyTorch
  (ruled unnecessary for now). The norms for measurement conditions (graph capture ON / freeDimensionOverrides / IO
  binding / checking EP partitioning, recording native EP or JSEP) have their source of truth in
  [runtime-landscape §4](research/2026-08-16-runtime-landscape.md).
- **Rolling generation events out to other families (waiting for demand)**: stage events for sbv2 / birefnet / depth /
  siglip2 (no step loop, so only stage transitions can be offered), and an AbortSignal cancellation slot in the
  **generation loop** of anima / irodori (today a throw from onEvent is the step-granular means of cancellation — the
  slot is kept in reserve). MOSS-Image's generation entry has neither events nor cancellation. **AbortSignal on the
  construction path is implemented for anima / irodori / Wan / MOSS** (`anima.PipelineOptions.signal` — checked at stage
  boundaries, passed through to the fetch layer, `signal.reason` propagated as is), so that is the precedent for the
  style (the construction `signal` of sbv2 / birefnet / depth / siglip2 / gemma / umT5 is only passed through to
  the fetch layer, with no checks at stage boundaries). **The generation-loop slot is implemented on the LLM surface**
  (ADR [0083](decisions/0083-generation-api-surface.md) decision 5) **and on Wan** (`wan.GenerateRequest.signal`) —
  rolling it out to other families still waits for demand.
- **RAM-saving sequential tile assembly for large anima resolutions (filed by the ruling of 2026-08-24)**: if VAE decode tiles
  can be composited sequentially without accumulating them, the peak RAM drops (`decodeTiled` still accumulates all tiles in an array before
  compositing). The original motivation, restoring acceptance of the 8 resolutions, was achieved separately by the evenly spaced snap placement of the ADR
  [0033](decisions/0033-vae-fixed-tile-decode.md) addendum.
- **RAM-saving sequential tile assembly for Wan's VAE (filed 2026-10-11, Codex deep review R6A-016)**: the Wan version of the anima
  candidate above. `decodeWanVaeTiles` (`packages/models/src/wan/vae-tiles.ts`) accumulates all tiles in an array, then allocates the final video and
  composites, so (computed when filed, on Wan2.1's 832×480 × 81 frames) the 12 tiles' 764,411,904 B and the output's 388,177,920 B are alive at the same time
  (computed from the shapes; RSS not measured). Candidate: decode row by row, paste into the output, and keep only the row above and the tile to the left. Conditions: keep the blend
  order (vertical → horizontal), and decide adoption after confirming bit identity with today's output by a Uint32 comparison. To measure: RSS for 33 / 81
  frames, readback wait, GPU time (for Wan2.2, measure the same quantities at 1280×704 and at the exit of patchify space).
- **Avoiding duplicate downloads of sha256-identical files across repositories in hub (external feedback proposal ⑥, low priority)**:
  the fetch layer's cache key is already a content key (`['hf', kind, repo, path, sha256]` — ADR
  [0080](decisions/0080-hub-fetch-cache-050.md)), which removed duplication across revisions, but `repo`
  remains a key element, so across repositories the file is fetched again. Proposal: drop `repo` (or add an alias keyed by sha256 alone).
- **cache-less streaming mode** (a prerequisite for the 26B A4B class — the CacheStorage quota is the first wall): phase 1
  (streaming prefetch) cannot fall back to plain fetch without CacheStorage and stays fail-loud
  ([limitations](limitations.md)). Revival = real demand at the 26B A4B class. The first unit is one design memo on "whether sequential reads of phase 2 alone
  work with a source that has no CacheStorage".
- Pinning down the cause of the Metal numeric difference (known-issues); lifting the diagnostics / measurement constraints of the resident path.
- **Spike, if needed: rounding barriers in the states-form attention for Metal** (known-issues, the Metal kernel-check
  section; ruling 2026-11-13: record first, spike later). Put the XOR rounding barrier on `q · scale` / `k · scale`
  in ①′ and the folded ①′, then on `p` in the unrolled PV forms and the read-only reader. Check that the NVIDIA words
  and sha rows do not change, measure the Gemma 4 decode speed (drop it if it costs speed), and run the workbench's `kernel-check` entry
  on the M2 and the RTX 5070 Ti. The folded side's Metal form is unknown, so it may still differ. If D3D12's F = 4
  difference (perf-ledger K-95) has the same cause, E4B could take the folded form.
- **MoE page-fault**: PoC done in a spike outside the repository (2026-09-01) — the readback of a miss can ride on the
  round trip that decode already pays, with zero extra synchronization, and the output is bit-identical to direct
  binding; the PoC's miss cost was dominated by one re-execution fence of about 11 ms from Deno's 10 ms sleep. Since then
  the opt-in exact expert cache (ADR [0146](decisions/0146-exact-expert-cache.md)) pays a miss with a re-run, and
  Chrome's fence and upload costs are measured there ([research 2026-11-08](research/2026-11-08-gemma4-26b-moe-cache.md)
  §6.1). Whether the spike's mechanism still adds anything next to it is not ruled. The start condition is
  subordinate to parked "value-dependent execution selection in the IR". The spike itself was deleted on 2026-11-24 (its
  Deno measurements are superseded by the Chrome ones above); the findings in this item are what remains of it.
- The MoE seam (fixed-k routing can be expressed with static shapes — do not bake the absence of experts into the dense API).

- **Remaining items of GEMV row blocks (filed 2026-09-07, consequence of K-21)**: ① a sweep of the parallelism target
  (16384, the saturation point of the RTX 3080 Ti — limitations; the M2 kept the default) on integrated GPUs; the
  override is the static Session option `linearGemvRowsThreadTarget` ② the shader analysis cost on Tint (Chrome, and
  Dawn under Node) is unmeasured; the only measurement is on naga ([research 2026-09-07](research/2026-09-07-gemv-rows-k21.md))
  ③ the Metal u32 check is also unmeasured for the 13 row-block shapes (known-issues).

- **Anima: iteration residency inside the DiT stage only** (filed 2026-09-07 — Codex performance investigation 04 §Anima): keeping the current design that creates and returns a Session per stage
  (a VRAM invariant), patchify the initial latent once inside the DiT stage, reuse the RoPE / cond and uncond embeddings /
  timestep material across iterations, run DiT output → CFG → Euler / DPM++2M update in the same token layout, and unpatchify only at the end.
  The responsiveness of `copyLatents` / onEvent / abort is a contract of the public surface, so it is not cut (also measure a boundary that finishes every few steps).
  **Making only the fixed inputs resident was measured — no gain** (2026-09-10, 1024px / CFG1 / Euler8, all steps / PNG identical).
  Iteration residency including latent / scheduler, and CFG>1, are unverified ([measurements](research/2026-09-10-codex-mtp-optimization.md#ホスト待ちと既存融合の追加測定)).

- **Whether to retire the slot backing before the bucket run** (filed 2026-09-07, limitations "prefill buckets"): the bucket run of the last chunk
  (the miss run) allocates temporaries in the arena while the chunkLength-shaped backing is still loaded, and the uncounted window carries
  "the miss run's arena temporaries (at most one bucket shape)" (with the default ladder, 768 shape + 256 shape ≈ 1.33 times).
  Retiring the activation backing first in generation's miss run removes the window, but the next 768 chunk then needs one more
  rebuild. Rule after seeing whether it helps on 4 GB class devices.

- **A summarizing overflow policy for ChatSession**: `onOverflow` is replaceable, so it goes in as one policy
  implementation. The reconsideration condition "after widening the window" was met by ADR
  [0091](decisions/0091-gemma4-host-rope-variable-capacity.md) (capacity is a runtime knob)
  — this is where the deferral statement in the ADR [0083](decisions/0083-generation-api-surface.md) addendum points.

- **Measuring HF CDN concurrency**: once the per-connection limit is measured, re-file raising the download parallelism constant or splitting the parts
  toward the end more finely (the download slot improvement itself is killed —
  [research 2026-09-02](research/2026-09-02-cold-load-dl-timeline.md)).

- **Re-evaluating the GPTQ sweep**: the default stays as is (settled); the opt-in implementation is kept (source of truth =
  [research 2026-08-31](research/2026-08-31-gptq-axes-sweep.md)). Revival condition = re-evaluation with **multiple models ×
  16× calibration data** (a new gemma4 calibration rig is also on hold until then).

- **Moving norm's 1/dim to the host is on hold** (a real-GPU probe comes first; low cost-effectiveness. Making the reduce identity's
  params −inf stays as is = ruled as a set in the same frame as W-2/W-3) / **tolerance option B** (adds a
  reduction-scale term to `allclose` and the `Tolerance` type in `packages/runtime/src/reference/allclose.ts`, which are
  internal but shared by every test tolerance, the e2e ones included — option A's per-op table is implemented.
  [research 2026-08-31](research/2026-08-31-op-tolerance-measurement.md) §8.2).

- **Adjacent filings of the memory management wave** (source of truth = ADR [0089](decisions/0089-memory-limits-preflight.md)
  Consequences / ADR [0090](decisions/0090-shard-spec-v3-tensor-pieces.md)):
  allocation in `GpuContext.createResident` still relies on errorScope (run-time transients fail before allocation in the planning-time
  preflight) / the positioning of `fromAssets` / the reference-first general rule for
  large assets.

- **Handle the N % 4 remainder of fused attention's a8 / s16 on the declared path (filed 2026-10-10)**: today, for shapes where the key length N
  is not a multiple of 4, ③ PV and the S storage fall back to f32 (docs/limitations.md; decided by `attentionRoute`). Key points:
  ③ PV's i8a8 needs the remainder in the A tile fill (n ≥ N as 0) and a `quantize_rows` variant that zero-pads the row width to a multiple of 4.
  The f16 storage of S needs the write race on u32 words that span rows removed structurally, passing S's row width as a uniform separate from N
  to ①②③ (both dense / i8a8). Both touch kernels shared with linear (`quantize_rows`, the GEMM skeleton), so
  keep the output for existing keys with N % 4 == 0 byte-unchanged (the snapshots are the detector). Start condition: when there is a request to use Anima resolutions that are not
  multiples of 32 px in practice, or when a family that accepts N % 4 != 0 shapes has an a8 / s16 preset.
  MOSS-Image accepts such shapes with an a8 preset, but its preset runs them on the online
  kernel, which pads the key axis (ADR 0132 addendum of 2026-10-27); it meets the condition only on a device with
  neither online form, where the practical preset runs the three dispatches with S in f32 and, where S % 4 != 0,
  ③PV in f32 too (ADR [0138](decisions/0138-moss-image-dit-vae.md) decision 10).
  Kill criterion: measured VRAM and speed on those shapes show no difference against today's path that falls back to f32.

## release — standing release gates and gates of a first publication

- Real-asset CI gate (GitHub CI does not exercise local assets; the all-skip guard covers the empty case): decide on promoting goldens to fixtures / fetching assets in the release gate
- Writing up the repository root README; verifying sideEffects of the JSR npm compatibility layer. **Out of scope for 0.8.0
  (ruling 2026-09-03 — replaced with a form whose Status line alone says it is a stub). Revival condition = 1.0 or
  a public announcement**, and starting requires re-measuring the bundle size (the gzip measurement of 2026-08-16
  is outdated by the additions of the gemma4 generation API, the GEMV family and the tokenizer)
- Licence interview (human confirmation of export-recipes' per-family provenance per upstream revision; it runs at every publication — release-runbook).
  The rows of the per-family ledgers (`tools/export-recipes/<family>/THIRD_PARTY_NOTICES.md`) that the interview of
  2026-09-25 and later publications left Unrecorded or Unverified — among them the revisions of modernbert-ja-310m and
  Semantic-DACVAE-Japanese (parent), the Civitai permission fields of anima-wai-v1.0, depth_anything's weights licence,
  the code licence of the deberta ledger's code-dependency block and the Gemma 4 rows — were settled on 2026-11-26
  against the repository, the local snapshot or the upstream's public page; the uploads that follow from that check
  are the licence-ledger entry of `now`.
  The machine-readable place for the upstream revision is the container's `provenance.upstreamRevision`
  ([container-v1](container-v1.md) §2.3). The recipes of anima and irodori (main and dacvae), and
  gemma4's `export.py`, still declare a `PROVENANCE` without it, so they **start filling it at their next re-export**
  (through `tools/export-recipes/_shared/upstream.py`; on the same occasion as the `sym_max` field of W-G4-4, which
  `Provenance` does not have yet)
- **Gate for the first PyPI release of `karume` (tools/exporter): no upstream copy in the core wheel** (ruling 57 a,
  2026-11-01). `custom_ops.py` holds a verbatim copy of transformers 5.14.1's `l2norm` / `torch_chunk_gated_delta_rule`
  as the eager body of `karume::gated_delta_scan` (ADR 0135 decision 5), with a third-party notice comment. That
  conflicts with ADR 0065 decision 7 (the core wheel holds no copy of an upstream model implementation; the boundary
  test catches imports, not copies), and the wheel's `license-files` carry only MIT. Fix before the first upload: core
  keeps the op's schema and fake only, and the qwen3_5 recipe (which already depends on transformers) registers the
  eager kernel by importing upstream's function — no copy anywhere, and the "verbatim copy" MUST disappears with it.
  ADR 0065 itself stays: core does not take a transformers dependency
- Re-ruling on the policy of "separating the semantic surface from the implemented subset" for the ops that predate it
  (attention / deform_conv2d / gather / conv_transpose1d / upsample_bilinear2d — a unified rule that does not turn the
  observed subset into op semantics; filed 2026-08-15, ADR [0064](decisions/0064-entry-door-generality-axes.md) decision 1
  and its withdrawal of 2026-10-18). Order not ruled

## parked (with revival conditions)

- **Quantized weight delta as a way to ship or store a LoRA** (on hold, the maintainer 2026-11-15). The integer difference
  between `Q(W + ΔW)` and the distributed `Q(W)`; the measurement is
  [research 2026-11-15](research/2026-11-15-quantized-weight-delta.md). Too heavy as a replacement for a LoRA file.
  Revival = a need to keep a converted int8 container per LoRA. Not measured then: a real LoRA file, `int4`.

- **Gemma 4 MTP (speculative decoding with the official drafter)**: the source of truth for the current state and the remaining items is the K-20 row of [perf-ledger](perf-ledger.md)
  (remaining = M2 warm re-measurement of exploreMax 512, ⑥ k=7 + 3-value gate (awaiting a ruling), attribution of ⑩, 4-C docs). The history of stages 1 to 4-B and K-21 / H-15 is in
  the item "performance wave K-21 → H-15 done" of the [archive](research/2026-10-10-backlog-archive-0.12.0-to-0.13.0.md).

- **Value-dependent execution selection in the IR (prerequisite for dynamic MoE expert residency)** (ruling 2026-08-31 — not adopted).
  Per-expert load / eviction is a triple conflict among ① the container's merge layer (`bindDeclarations` — the krm entry `bindGraphs` also delegates to it; the binding table's
  full comparison is `validateAgainstGraph`), a check over all entries that matches the bindings of every initializer before the weights are fetched, ② the immutable Map of resident weights, and ③ the absence of value-dependent execution selection in the IR, so it is not a feature addition but a redesign across 3 modules (measurement record =
  [research 2026-08-31](research/2026-08-31-freetoken-moe-over-arraybuffer.md)). The default keeps every expert resident
  in VRAM and budgets by total parameters unless the opt-in exact expert cache is chosen ([limitations](limitations.md)):
  since then `expert_linear` (ADR [0145](decisions/0145-gemma4-26b-moe-resident.md) decision 2) removed ③ for fixed-k
  compute, and the exact expert cache (ADR [0146](decisions/0146-exact-expert-cache.md), the maintainer's ruling of
  2026-11-09) removed ② for experts only, without touching ①.
  Adding a "not-yet-arrived initializer" slot is also deferred as subordinate to this item (same ruling). Revival = real shipping demand for an MoE
  that does not fit in VRAM. The first homework then = a close first-hand reading of predictive offloading (SiDA arXiv:2310.18859 / HOBBIT
  arXiv:2411.01433) (the current reading: the readback can be removed, but the wall of keeping the host-side pool resident remains).
  The page-fault mechanism is **PoC'd in a spike outside the repository; practical viability uncertain** (the spike is deleted; its findings are in the
  later section "MoE page-fault").

- **Port of SBV2 `adjust_word2ph`** (ruling not to adopt, 2026-08-21 — ADR 0072 decision 8). The word2ph redistribution for accepting edits that change
  the phoneme count (replacing readings that do not align with word boundaries). The reference is the **upstream**
  Style-Bert-VITS2 semantics (LCS diff + 1..6 clamp, the residue raises), not the fork that AivisSpeech
  pins, which "forces consistency by even increments and decrements" (no silent approximation).
  Revival = real demand for reading edits that cannot be expressed with overlays.
- hub Range parallel + prefetch — revival = fragmented repositories coming back (perf L-3)
- Making GPU timestamps an estimation source, full f16 (option γ), SBV2's engine-dependent NFC
  (`packages/models/src/sbv2/text/tokenizer.ts` uses plain `normalize("NFC")`; first check that DeBERTa's normalizer
  needs NFC, then take the segment-table method of `packages/models/src/text/qwen2-tokenizer.ts` —
  [research 2026-08-03](research/2026-08-03-demo-w8-perf-recon.md)), regenerating the f32 anima series
- The by-design constraints (rank≤4 / OOB NaN / non-finite input / zero-element dimensions / cancellation granularity and others) have their source of truth in
  limitations.md — only items with real demand are promoted here
