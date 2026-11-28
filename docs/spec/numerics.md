# Numerics: the numeric requirement and what runs under it

What the runtime does now. Reasons are in ADR [0152](../decisions/0152-maintained-specs-and-declared-numeric-requirements.md)
(decision 2) and ADR [0147](../decisions/0147-numerics-and-kernel-adoption.md); work that is not built is in the
[backlog](../backlog.md).

## The reference kernel and the band

- Every op has one reference kernel. Its output on a device is that device's reference for the op.
- Every op has a band: the tolerance a kernel's output must stay inside against an f64 evaluation of the op
  (`packages/runtime/src/reference/op-tolerance.ts`). An op without a row in that table fails; there is no default band.
- Bits are compared on one device. No level requires two devices or two backends to give the same bits.

## Levels

| Level | Meaning |
| --- | --- |
| `exact` | The reference kernel's bits on this device. |
| `reorder` | The summation order may differ from the reference kernel's. The error stays inside the op's band, and two runs of the same input on one device give the same bits. |
| a named approximation | Anything else. It is asked for by its own option and is never implied by a level. |

`exact` does not mean "accurate" or "the same on every GPU". A `reorder` kernel can be closer to f64 than the
reference kernel.

## The declaration

`SessionOptions.numerics` is `{ level?, ops? }`.

- `level` is `"exact"` or `"reorder"` for the whole model. Omitted, it is `"exact"`.
- `ops` gives a level per op kind: `linear`, `attention`, `rms_norm`. An op kind's own level wins over the model's, in
  either direction.
- There is no per-node scope.
- A level admits strategies; it does not name one. Declaring `reorder` for an op kind that has no `reorder` strategy
  is not an error: that op kind runs its reference kernel.
- A value outside this shape fails at Session construction: a value that is not an object, a level outside the two, an
  unknown field, an unknown op kind. An unknown key is never read as "not declared".
- The memory estimate takes the same declaration and derives the same kernels from it, up to what a kernel choice
  takes from the adapter's geometry profile: an estimate has no adapter and reads the default profile's
  ([geometry-profiles.md](geometry-profiles.md#the-gemv-choices-of-linear)).

## What a level selects

The selection is one derivation, shared by Session construction and the memory estimate
(`executionKnobDefaults` in `packages/runtime/src/runtime/session-options-check.ts`).

| Op kind | At `exact` | At `reorder` |
| --- | --- | --- |
| `linear` | The reference GEMM, and the GEMV kernels checked to give its bits. | With `linearCompute: "f32"`: the parallel GEMV on the shapes of its eligibility table, at 1 to 8 rows; other shapes and row counts keep the `exact` kernels. With `linearCompute: "a8"` or `"f16"`: that approximation's kernels, unchanged. |
| `attention` | The sequential reductions of the states form. | The parallel reductions of the states form, with the row statistics folded into PV where the shape admits the fold. The other form of attention has no `reorder` strategy. |
| `rms_norm` | The workgroup reduction. | The workgroup reduction (no `reorder` strategy is selected). |

The eligibility table of the parallel GEMV is the Session's geometry profile's (`linearGemv.parallelShapes` —
[geometry-profiles.md](geometry-profiles.md#the-gemv-choices-of-linear)). A row names a weight storage, a weight shape
and, for int4, the group length:

- Every storage the GEMV kernels read can have a row: int2, int4, int8, bf16, f16 and f32.
- A row serves 1 to 8 rows of the activation with one kernel and one summation order, so a decode step and the
  verification of a few rows give the same words for the same row.
- A float-stored weight (bf16, f16, f32) has no sequential GEMV past one row. At `exact` its 2 to 8 rows run the
  GEMM; at `reorder`, on a shape with a row, they run the parallel GEMV.
- A float-stored weight takes the parallel GEMV's plain form or its staged-activation form, as its row says. The
  packed-activation form, the linear→static_quantize fusion and the subgroup form exist for the integer storages
  only: a float-stored linear is never paired with packed activations, is not fused with a following
  static_quantize, and under the subgroup strategy runs the plain or staged form, which sums in the same order.

Each strategy's level and the kind of evidence it carries are stated in the strategy tables
(`packages/runtime/src/runtime/linear-strategies.ts`, `state-attention-strategies.ts`).

An op outside these kinds runs the same kernels at every level. Where it has more than one, the others are checked to
give its reference kernel's bits and the choice is a static rule of the shape, as for `linear`'s GEMV kernels:
`expert_linear`'s reference kernel is its one-row form, and a run of 2 to 768 tokens over weight rows of 64 words or
more takes the grouped form, whose words are the one-row form's (`expertLinearGrouped` in
`packages/runtime/src/kernels/expert-linear.ts`; the GPU tests and the `kernel-check` entry compare them).

### Strategies that depend on the adapter

The subgroup GEMV, the subgroup RMS reduction and the byte-plane GEMV are `reorder` strategies whose gain depends on
the adapter. A strategy that was not measured to gain on an adapter is not selected there, and nothing is tuned at
run time. No adapter has such a measurement, so no Session selects them. They run through the private Session key
`REORDER_STRATEGIES`, which the kernel checks and tests pass; it is not part of the public surface.

### Strategies admitted only by a private key

The split-K GEMM (`packages/runtime/src/kernels/linear-splitk.ts`) is a `reorder` strategy of `linear`, contract
class R (only the order of the additions differs):

- It is the split of the reference GEMM: the same kernel, at the tile geometry the reference GEMM takes for the row
  count and with the same weight decode, runs over one slice of the K tiles per workgroup of the dispatch's z axis.
  The tiles are dealt out in whole tiles, as evenly as they go: each slice takes the tile count divided by the slice
  count, and the first slices one more where it does not divide. Each slice is summed from 0 in the reference GEMM's
  ascending order; a second pass adds the slices' partial sums in slice order, then the bias, last.
- It reads every weight storage the reference GEMM reads under f32 compute: f32, f16, bf16, int8, int4 at any group
  length, int2. The f16 compute variant has no split.
- `exact` never selects it. With one slice its two passes give the reference GEMM's words on every tile geometry the
  linear GEMM takes; that is the kernel's structural check, not a form any Session runs. Its four-point check is the
  `linear-splitk` kernel check (`packages/kernel-checks`), which the runtime's GPU test and the workbench's
  `kernel-check` entry run.
- No level, preset or geometry profile selects it. It runs only through the private Session key `LINEAR_SPLIT_K`,
  which its kernel tests pass; it is not part of the public surface. Under that key a linear takes it when it
  computes in f32 (`linearCompute: "f32"`, or `"a8"` for a float-stored weight, which a8 leaves in f32), neither the
  i8a8 path, a packed pairing nor the GEMV family takes it, and the slice rule cuts its K: the largest of 16, 8, 4 and
  2 slices whose shortest slice holds at least 16 K tiles (256 terms; the reduction's last tile may be partial).
- Its partial sums are a temporary of `slices × m × n` f32 values between its two passes. The memory estimate takes the
  same private key and counts them. It resolves the strategy with the default profile's GEMV choices, so on a shape
  only the adapter's table gives a parallel GEMV row it counts partial sums the Session, which takes the parallel
  GEMV there, does not allocate ([limitations](../limitations.md), the section on `workspaceBytes`).

## Named approximations

Each is its own Session option. A level never turns one on.

| Option | Values | Requires |
| --- | --- | --- |
| `linearCompute` | `"f32"` (default), `"a8"`, `"f16"` | — |
| `convCompute` | `"f32"` (default), `"a8"` | — |
| `attentionCompute` | `"f32"` (default), `"f16"`, `"a8"` | — |
| `attentionScoreStorage` | `"f32"` (default), `"f16"`, `"none"` | — |
| `fullStateStorage` | `"f32"` (default), `"f16"` | — |
| `packedStaticQuantize` | boolean | `linear` at `reorder` and `linearCompute: "f32"` (it is a form of the parallel GEMV) |
| `integerGemv` | boolean | `packedStaticQuantize: true` |

A combination that breaks a requirement fails at Session construction.

## Fusions

- A fusion that spans several ops applies only when its numbers meet the strictest level among those ops.
- Three built-in fusions give the bits of the unfused plan, so they apply at every level, wherever they match:
  rms_norm→add (`rmsNormAdd`), linear→static_quantize on the parallel GEMV (`linearStaticQuantize`) and
  gelu_tanh→mul→static_quantize (`geluMulStaticQuantize`). They have no option.
- Each is checked against the same graph without the rule, compared as u32 words
  (`packages/kernel-checks/src/fusion-twins/`). The test-only Session key `DISABLED_FUSION_RULES` leaves rules out by
  name to obtain that side; it is not part of the public surface.

## Presets and explicit options

- Order of precedence: an explicit option, then the preset's declaration, then the runtime's default (`exact`, no
  approximation).
- A preset declares its requirement in the manifest: `session.numerics` of a quant, with the same shape as the Session
  option, beside the approximation options it names. A `session` key outside the vocabulary rejects the manifest
  (`packages/hub/src/manifest.ts`).
- A pipeline composes the preset's `numerics` with an explicit one per field: the explicit `level` if given, else the
  declared one; per op kind, the explicit level if given, else the declared one. An explicit
  `{ ops: { attention: "exact" } }` keeps the levels the preset declares for the other op kinds
  (`resolveSessionOptions` in `packages/models/src/session/options.ts`).
- The check of the combination runs on the composed settings, not on the declaration alone.
- The composed settings are then judged on the graphs of the Sessions that receive them
  ([below](#which-options-a-graph-accepts)); no family keeps a table of the keys it accepts.

## Which options a graph accepts

A pipeline judges the composed settings at admission, on part 0 of each component whose Session
receives them, before any weight part is fetched (`resolveSessionOptions` in
`packages/models/src/session/options.ts`, over `sessionOptionApplicability` of `@karume/runtime`).

- **What is judged.** Each named approximation set to a value other than its reference value:
  `linearCompute`, `convCompute`, `attentionCompute`, `attentionScoreStorage`, `packedStaticQuantize`,
  `integerGemv` (and `fullStateStorage`, which the runtime function judges; it is not in the manifest
  vocabulary — Gemma 4 judges its explicit `fullStateStorage` on the same receiving Sessions by the
  same rules, and refuses it as a `ModelInputError`). `numerics` is not judged: a level admits strategies and demands none. A reference
  value (`"f32"`, `false`) selects nothing and is accepted.
- **Per Session, per (key, value).** From static facts only — op kinds, weight storage (from
  `planWeightResidency`), n / k / group, and the dimensions the declaration fixes — a value has
  places (the ops it selects a kernel for at some binding) and may have a refusal (a combination no
  kernel implements, or a guard the static dimensions already break). A symbolic dimension can take
  any value at some binding: a place counts where some value gives one, and a refusal that reads it is
  left to the first run.
- **The union rule.** A value is refused when any Session that receives the key has a refusal;
  otherwise it is accepted when at least one of them has a place, and refused when none has (it
  would change nothing).
- **The declaration on its own.** When explicit options are given, the preset's declaration is
  judged first, whatever they set: a declared value the receiving Sessions cannot run, or have no
  place for, is refused also when an explicit value replaces it. The declaration is judged alone;
  when it breaks a combination alone — `packedStaticQuantize` without the linear level `reorder`,
  which the caller may supply — it is judged with the caller's values for the keys it leaves unset;
  when that breaks a combination too, only the composed settings are judged (the combination check
  on them stands). The composed settings are judged next.
- **Routing.** A family states which of its components receive which keys (its `*_SESSION_ROUTING`);
  a component it does not list is built with the runtime defaults. Wan's VAE decoders receive
  `convCompute` alone; a text stage receives nothing. A component that borrows weights is judged
  with its lender's graph: it binds the lender's resident record, its storage class and the conv3d
  w8a8 layout the lender's upload gave it.
- **The Sessions of this load.** The receiving Sessions are the ones the load builds: Gemma 4 builds
  its drafter only under `speculative`, EmbeddingGemma its towers only when they are requested. A
  value can therefore be accepted on one load and refused on another: on Gemma 4's presets with a
  float target, `linearCompute: "a8"` is accepted only under `speculative` (the int8 drafter has
  its places), and `"f16"` only without it (the drafter cannot run it).
- **Refusals**, read from the functions execution refuses with: for linear, `linearComputeViolation`
  (i2 storage computes in f32 only; f16 compute on i8 or i4 storage; under the i8a8 path, k above
  131,072 on i8 storage, a group above 2,113,664 or more than 2³² − 1 weight elements on i4 storage);
  for fused attention, `fusedAttentionViolation` on the route of the static dimensions (a8 with a
  mask, with a band, with GQA when both head counts are static, with a head depth D or a **static**
  key length N above 131,072 — a symbolic N is left to the first run); for the states form and the
  readonly form, any value but `"f32"` of either attention option; for the full state slots, f16
  storage with an odd static depth; for `packedStaticQuantize` and `integerGemv`, a binding the
  packed pairing is planned at that the planner refuses (the refusal names the binding).
- **Places.** `linearCompute: "a8"`: the linears the i8a8 path takes; `"f16"`: the float-stored
  linears. `convCompute: "a8"`: the conv3d nodes whose int8 weight the w8a8 kernel takes.
  `attentionCompute: "a8"`: the fused attentions where ①QK or ③PV takes the i8a8 stage at some
  binding; `"f16"`: every fused attention. `attentionScoreStorage`: the fused attentions whose shape
  condition holds at some binding. `packedStaticQuantize`: the `static_quantize` values the fusion
  pass hands over as packed int8 — its own decision from its first scan, under the fusion context a
  Session with these settings builds, planned at bindings where every symbol takes one value from 1 to
  8 (a symbol that is the whole last dimension of a linear's activation takes that linear's k);
  `integerGemv`: among their readers, the linears that read them with the integer GEMV.
- **The same on every device.** A place that reads a geometry profile (the packed pairing) counts
  when the default profile or any built-in profile gives one. A profile injected with
  `acquireGpu({ geometryProfile })` is not read: an injected table that adds a packed row for a shape
  no built-in table has is not seen by admission.
- **Messages and types.** A refusal names the family's subject, the key, the value (as JSON:
  `"a8"`, `true`) and the reason, in one of three forms:
  `<where>: <key> "<value>" cannot run on '<component>': <the runtime's refusal>` (the first
  receiving Session with a refusal);
  `<where>: <key> "<value>" has no effect: no op of '<component>' takes it at any input shape`, with
  every receiving Session of the key named, joined with ` / ` (`no op of 'dit' / 'dit_skip22' takes
  it …`); or `<where>: <key> "<value>" has no effect: no component of this model receives it`, when
  no receiving Session's route takes the key. Its
  type follows where the refused key's value comes from: an `Error` when the value is the
  declaration's (the caller did not set that key, or the refusal is of the declaration judged on its
  own), whatever else the caller set, and a `ModelInputError` when the caller set it. A broken
  combination involves several keys: it is an `Error` when the declaration alone breaks it the same
  way, and a `ModelInputError` otherwise.
