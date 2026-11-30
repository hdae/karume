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

A combination that breaks a requirement fails at Session construction. The string values are exported as
`SESSION_OPTION_VALUES` (`@karume/runtime`), the reference value first: the accepted sets the check reads, which
`@karume/models` reads too (the manifest reader keeps its own lists — `@karume/hub` does not depend on the runtime).

## What a device switches

A value whose kernels need a device feature the device lacks has a defined path to run on instead, toward the
reference or with identical numbers:

| Requested | The device lacks | Runs | Numbers |
| --- | --- | --- | --- |
| `linearCompute` or `attentionCompute` `"f16"` | the feature `shader-f16`, enabled | that option as `"f32"` | those of `"f32"` |
| `linearCompute`, `convCompute` or `attentionCompute` `"a8"` | the WGSL language feature `packed_4x8_integer_dot_product` | the same value, its integer dot product emulated | identical |
| `attentionCompute: "a8"` | an integer attention the attention canary trusts ([below](#the-attention-canary)) | `attentionCompute: "f32"`; `attentionScoreStorage: "none"` as `"f32"` (`"none"` is a8 only), `"f16"` kept | those of the values it runs |

- **One derivation.** `deviceSwitches(options, device)` (`@karume/runtime`) returns the options a Session given `options`
  runs on that device and the switches that made them, each with a key and a warning (what runs instead, what it costs,
  what makes it go away): `"f16-without-shader-f16"` and `"a8-without-dp4a"`. Nothing switches → the options given, and
  no switch. The third row is not a device fact but a measurement on the device, made at the first Session with
  `attentionCompute: "a8"`: `deviceSwitches` does not report it, and Session construction applies it (key
  `"attention-a8-untrusted"`). It reads only its arguments: `device` is `DeviceFacts`, plain data that goes through
  JSON as it is — the features the device enabled and its WGSL language features (arrays of strings), the measured
  subgroup lane mapping and the granted `maxComputeWorkgroupStorageSize` — that `deviceFacts(gpu)` reads from a
  `GpuContext` (copies, the feature lists sorted). Its rows are the table above; no other module keeps one
  (`packages/runtime/src/runtime/device-switches.ts`).
- **Once per device.** `applyDeviceSwitches(gpu, options)` derives the switches on `gpu`'s facts and gives each warning
  through `console.warn` the first time its key is given on that device; later calls on the device with the same key are
  silent, whoever calls.
- **A device that requests only what works.** `acquireGpu({ shaderF16: "available" })` requests `shader-f16` when the
  adapter lists it, and otherwise acquires the device without it, with no error and no warning. The feature's
  known-answer run is checked as for `shaderF16: true`; where it misses on a device granted the feature (a wrong
  answer, or a validation or internal error at pipeline creation), the device is acquired again on a fresh adapter
  without it and the miss is told once on that device (key `"shader-f16-canary-failed"`), as
  `subgroups: "available"` does for the 32-lane subgroups. f16 compute on such a device switches as the table says.
  `shaderF16: true` still fails with a `GpuFeatureError` on an adapter without the feature and on a canary miss, and
  anything but a boolean or `"available"` fails the same way.
- **At Session construction.** A Session applies the switches through the same derivation and warning keys as
  `applyDeviceSwitches`, with the attention canary's verdict, right after the checks of its options and before it
  derives anything from them (the kernels the levels select, the fusion knobs): a switched Session is the Session of the
  values it runs — the same kernels, pipeline keys and output words as a Session given those values. The diagnostic
  pipeline keys show what ran. Nothing fails for a missing `shader-f16` or an untrusted integer attention.
- **In the Session's diagnostics.** `session.diagnostics().deviceSwitches` holds the switches its construction made,
  in the order they are derived (f16, the untrusted attention, the a8 emulation), each with its key, the options it switched and its warning: the value construction's
  derivation returned, fixed at construction. A row is there whether or not its warning was printed for this Session
  (an earlier Session or an admission on the device may have told it); nothing switched → an empty list. The online
  attention's fallback ([below](#the-online-attention-without-room-for-it)) is not a row: it shows in the pipeline
  keys.
- **A load of `@karume/models`.** A preset's `gpuFeatures` is a request, not a requirement. A pipeline that acquires
  its device asks for each feature the preset declares, and each its composed settings need (`shader-f16` for an
  f16 compute), as `"available"` (above), and applies the switches of its composed settings right after the
  acquisition; a load given a shared `GpuContext` applies them at admission, after the admission's own
  refusals (a load the admission refuses tells no switch) and before any weight part is fetched.
  Both go through `applyDeviceSwitches`, so a switch is told when the device is in hand and the Sessions' own
  calls are silent; the warning says how to re-acquire (`acquireGpu({ shaderF16: true })`). `@karume/models` keeps
  no table of which value switches. A preset's `requiredLimits` stay a requirement: a GPU short of one is refused
  before the weights are fetched.
- **Refusals do not depend on the device.** A combination no kernel implements is refused on the requested values, not
  on the switched ones: `linearCompute: "f16"` on int8, int4 or int2 weights, and any value but `"f32"` of either
  attention option on the states form or the readonly form, fail on a device without `shader-f16` with the error a device
  with it gives, at the same point; so do `attentionCompute: "a8"` with a mask, a band or GQA, and the i8a8 reduction
  guards, where the attention canary's untrusted verdict runs a8 attention as f32. The point is the first run: its plan
  step, before fusion, judges every linear of the plan on the requested `linearCompute` (so a linear a fused step would
  take on the switched value is refused too), and the build of an attention op judges it on the requested attention
  values.

### The attention canary

At the first Session with `attentionCompute: "a8"` on a device that lists `packed_4x8_integer_dot_product`, a canary runs
the integer kernels of fused attention (①QK and ③PV at the geometry the Session runs, with the dp4a built-in, and
emulated when that misses) against a known answer, once per device (`decideAttentionI8a8Dot` in
`packages/runtime/src/gpu/attention-dp4a-canary.ts`). Its verdict, and what a Session does with it:

| Verdict | Attention runs | Told once per device |
| --- | --- | --- |
| `dp4a-exact`: dp4a matches the known answer | dp4a | — |
| `emu-exact`: dp4a misses it, the emulation matches it | emulated (`:dp4aEmu` in the keys) | `"attention-a8-emu-exact"` |
| `band-single-arm`, `band-both-identical`, `band-both-differ`: neither exact, inside the band of relative 1e-5 | the arm the canary chose | `"attention-a8-inexact"` (not bit-identical with other machines) |
| `untrusted`: both arms outside the band | f32, as the switch table says | `"attention-a8-untrusted"` |

A Session that is not a8, or that forces the variant with the test-only `I8A8_DOT`, runs no canary. Linear and conv3d a8
choose dp4a or the emulation from the WGSL language feature alone; the canary does not cover them.

### The online attention without room for it

`attentionScoreStorage: "none"` runs the online kernel at an attention whose head depth it takes (D = 64 or 128), in
one of two forms that give identical words: the subgroup form `sg32` where the device has usable subgroups (the
features `subgroups` and `subgroup-size-control` enabled, the WGSL language feature `subgroup_id` and the measured
linear lane mapping) and its tiles fit `maxComputeWorkgroupStorageSize`, else the workgroup-memory form `wg` where its
tiles and scratch fit. Which form ran shows only in the pipeline keys (`:sg32` / `:wg`); nothing is told.

| The online kernel does not run because | That attention runs | Told once per device |
| --- | --- | --- |
| the device holds neither form (at D = 128 `sg32` declares 31,232 B and `wg` 35,328 B, so a device without usable subgroups and a 32 KiB limit) | the three dispatches of `attentionCompute: "a8"`, with S in f32 | `"attention-online-fallback"`: the depth, both forms' bytes and the device's limit; `acquireGpu({ subgroups: "available" })` only where the `sg32` tiles fit and the device did not enable `subgroups` |
| the kernel does not take the shape (D is not 64 or 128) | the same three dispatches | — (the input decides) |

The decision, and its reason, is `decideAttentionRoute` (`packages/runtime/src/runtime/attention-route.ts`). The
Session tells the device's fallback when it first builds such an attention; the memory estimate, the fusion pass, the
tune benches and the applicability check read the same route and tell nothing. `deviceSwitches` does not report it: it
depends on the graph's head depths, not on the options alone; the device report below does.

### The device report

`deviceReport(graph, options, device)` (`@karume/runtime`, `packages/runtime/src/runtime/device-report.ts`) says what a
Session given `options` on `graph` runs on a device with the facts `device` (`DeviceFacts`), as far as the device
decides it, from those facts and the graph's declaration alone — no GPU, no weight:

- **`options` and `switches`**: the options the Session runs and the switches that made them, each with its key, the
  options it switches (`switched` — empty for the a8 emulation, which keeps the values) and its warning —
  `deviceSwitches(options, device)`.
- **`onlineAttention`**: per head depth, the graph's fused attentions that take the online kernel's shape at some
  binding under the options run, and what runs there: `"sg32"`, `"wg"` (identical words) or `"three-dispatch"` with the
  warning a Session gives for it — `decideAttentionRoute` on the device's facts, over the graph's static attention
  sites (a symbolic dimension read at the values the applicability check reads it at).
- **`features`**: the device features the Session's kernels use where the device has them, each with whether this
  device has it; without one they run another form of the same numbers: `"subgroups"` where some online attention
  runs the subgroup form on the same device with usable subgroups (the route on the facts with subgroups added),
  `"packed_4x8_integer_dot_product"` where a value is `"a8"` (the emulation row's own reading). Neither changes what is
  requested.
- **`attentionCanary`**: whether the attention canary decides part of the Session's a8 attention — the condition
  Session construction runs it under (`attentionCanaryRuns` in `packages/runtime/src/gpu/attention-dp4a-canary.ts`:
  a8 attention requested on a device that lists the dp4a built-in). Its verdict is a measurement at the first such
  Session on the device and is not part of the report.

Every part is a function Session construction or its first run's recipe derivation calls, on the same facts, and a
Session built on a device with those facts gives the report's warnings, within three limits:

- **Once per device.** Each warning key is told once per device, whichever Session meets it first; the online
  fallback's key does not tell depths apart, so where the report names the fallback at two head depths a Session tells
  the first it builds.
- **At the first run.** The online fallback is told when the first run derives that attention's recipe; a Session built
  and not run tells none of it.
- **The canary decides.** Where the attention canary's verdict is untrusted, the Session runs a8 attention as f32 and
  tells `"attention-a8-untrusted"` in place of the online fallback; the report, which has no verdict, names the fallback
  and says `attentionCanary`.

The choices of the geometry profile are not reported (forms of identical numbers, chosen from the adapter). Facts built
by hand can claim what no device measured.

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
- A pipeline that takes explicit options takes them as one nested option, `session`, of the type `SessionSettings`
  (`@karume/models`): the eight numerics options of `SessionOptions` — `numerics`, `linearCompute`, `convCompute`,
  `attentionCompute`, `attentionScoreStorage`, `fullStateStorage`, `packedStaticQuantize`, `integerGemv`. The type is
  the same for every family, not narrowed to the keys its graphs take (a revision of a distribution can change a
  graph). Gemma 4 (`gemma.Pipeline` and `gemma4QatMobile.Pipeline`), Anima and Irodori take it; the other families take
  no explicit option. On those three, every entry point that takes `session` (`fromPretrained`, `fromAssets`, Anima's
  `fromSingleFile`) refuses, with a `ModelInputError` and before anything is fetched: a key of `SessionSettings` given
  as an option of its own beside `session` (naming `session.<key>`); a `session` that is not a plain object (`null`, a
  string, an array, an instance of a class — naming what was given); and a key of `session` that is not a setting
  (naming it). It reads the caller's object once, into a fresh copy (each setting read once; `numerics` and its `ops`
  copied one level down): the composition, the judgement and the build read the copy (`sessionSettingsOf` in
  `packages/models/src/session/options.ts`).
- `fullStateStorage` is not in the manifest vocabulary: only a caller sets it.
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
  `integerGemv` and `fullStateStorage`. `numerics` is not judged: a level admits strategies and demands none. A reference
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

## The per-preset query

Every class of `@karume/models` that builds from a distribution (`fromPretrained`) answers, without a GPU, which values of
each setting the graphs of one preset take: `sessionSettingChoices(ref, options)` (`gemma.Pipeline`, `gemma4QatMobile.Pipeline`,
`anima.Pipeline`, `irodori.Pipeline`, `moss.Pipeline`, `wan.Ti2vPipeline`, `embeddinggemma.Pipeline`, `birefnet.Pipeline`,
`depthAnything.Pipeline`, `siglip2.Pipeline`, `sbv2.Pipeline`, `umt5.Encoder`).

- **Its options.** The same source argument as `fromPretrained`; the preset (`model`, `quant`, each defaulting as there);
  the options that decide which Sessions a load opens — Gemma 4's `speculative` and `vision`, EmbeddingGemma's `vision` and
  `audio`, Wan's `textEncoder` route; the component replacement (`components`); the fetch-layer knobs of
  `fromPretrained` and `signal`, without `onProgress`; and `device`, a device's facts to report on (`DeviceFacts` —
  `deviceFacts(gpu)` of `@karume/runtime`, or facts given by hand or carried as JSON), read once at the call and
  refused with a `ModelInputError` before anything is fetched when it is not of that shape (the feature lists not arrays
  of strings, the lane mapping not a boolean, the limit missing or not a positive integer) — all of
  `SessionSettingChoicesFetchOptions`, which every class's options include. Options that carry `session`
  or any of the eight settings as an option of its own are refused with a `ModelInputError` naming them, before
  anything is fetched (`assertNoSettingsInQuery` in `packages/models/src/session/options.ts`, called by every class's
  query): the query judges the declaration with one setting at a time, and a caller's settings are not an input.
- **What it reads.** The manifest, part 0 of each component the load opens, and the assets the family's admission reads
  before the weights (Gemma 4's PLE index, the RoPE base tables of Anima and Wan, MOSS-Image's training grid and
  batch-norm table): it runs the first half of the load (`admitContainerComponents` in
  `packages/models/src/hub/components.ts`) with the family's own load shape and admission, the functions its
  `fromPretrained` uses. No weight part and no manifest asset is fetched. It requests no adapter: the steps that read a
  device (a shared GPU's device switches and limits, the adapter's limits) run on the load only.
- **What a value's verdict is.** The verdict of the preset's declaration with that one setting set to that value — what a
  load given that one explicit setting would do on the same Sessions (`judgeSessionSettings` in
  `packages/models/src/session/options.ts`, the judgement `resolveSessionOptions` throws from): accepted, or refused with
  the text admission gives, without its subject. A family's own rule on a caller's settings, which its load throws before
  anything is fetched, refuses first with its text: Gemma 4's `speculative.gate` with `fullStateStorage: "f16"`
  (`gemma4SettingsRefusal` in `packages/models/src/gemma/pipeline.ts`, the one function both call), so a query whose
  `speculative` carries `gate` refuses `"f16"`. A value that needs other settings beside it is judged with them and names
  them (`judgedWith`): `attentionScoreStorage: "none"` with `attentionCompute: "a8"`; `packedStaticQuantize: true` with
  linear at `reorder` and `linearCompute: "f32"`; `integerGemv: true` with those and `packedStaticQuantize: true`. On a
  class without a `session` option the verdict is what the preset's graphs take: the class has no option to pass a
  setting through, so no load of it is given one, and the answer describes what its presets run and what their graphs
  could take.
- **The answer** (`SessionSettingChoices`, plain data, a fresh copy that shares no object with the family's tables or
  another answer — editing it changes no later query or load): the preset (`model`, `quant`); its declaration as settings
  (`declared`, the declared `numerics` among them); the receiving Sessions of the load (`sessions`: role, the settings each
  receives, the role it borrows weights from — `SessionSettingReceiver`); and, for each setting but `numerics` that one of
  them receives (`SessionSettingChoice`: the key and its values), every value of the runtime's vocabulary
  (`SESSION_OPTION_VALUES`; `false` and `true` for the two booleans), the reference value — what an omitted setting reads
  as — first, each (`SessionSettingVerdict`) with `accepted`, `refusal`, the places on each Session whose route takes the
  setting (`places`: the role and the `count` of ops; none for the reference value), `judgedWith`, and the device
  features the value's composed settings need to run as requested (`requiresFeatures`; without them it switches — see
  the device report) — the declaration's settings with the value and `judgedWith` (`"shader-f16"` for an f16 compute,
  one the declared settings leave in place included; the preset's declared `gpuFeatures` are not part of it, a load
  requests them besides), none for a value refused before a composition exists (a broken combination).
- **The device report.** Given `device`, each verdict also has `device`: per receiving Session of the load
  (`SessionSettingDeviceReport`), what it would run on that device with the value's composed settings — the runtime's
  device report ([above](#the-device-report)) on the settings its route hands it, the ones a load gives that Session:
  `switches`, the settings it is given that run as another value (`key`, `value`, `runs`, and `message`, the warning the
  Session gives for that switch — `linearCompute: "f16"` runs `"f32"` on a device without `shader-f16`; `attentionCompute: "a8"` keeps its value without dp4a, which runs emulated
  and shows under `features`); `onlineAttention`, how its online attentions run per head depth (`"sg32"`, `"wg"`, or
  `"three-dispatch"` with the warning a load gives); `features`, the device features its kernels use where the device has
  them, each with whether this device has it (`"subgroups"` for the online attention's subgroup form,
  `"packed_4x8_integer_dot_product"` for the int8 activations' dot product); and `attentionCanary`, whether the attention
  canary decides part of its a8 attention — decided at the first a8 Session on the device, not by the query. A value
  refused before a composition exists has no Session to report on (`[]`). Without `device` no verdict has the field: the
  answer is the device-free one. `@karume/models` keeps no table of which value switches.
- **Not reported.** `numerics` has no verdict: a level admits strategies and demands none, so every level is accepted on
  every graph. The attention canary's verdict (a measurement on the device) and the geometry profile's choices (forms of
  identical numbers, chosen from the adapter) are not part of the device report.
- **Cost.** A verdict plans what the runtime's judgement plans; a preset that declares packed activations plans the
  packed pairing. Within one query a judgement repeated is computed once, and the graphs are judged by
  `memoizedOptionApplicability` (`@karume/runtime`, the judgements `sessionOptionApplicability` gives): each graph is
  planned once at each of the pairing's bindings (a plan reads the graph alone), and the pairing is computed once per
  graph, residency plan, lender and set of fusion knobs (what it reads) — the candidates of one query take one or two
  such sets. A load judges with `sessionOptionApplicability`, which plans each binding once per call (the profiles'
  passes share the plan; a plan reads no profile).
