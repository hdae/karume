# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The JSR packages (`@karume/runtime`, `@karume/hub`, `@karume/safetensors`, `@karume/convert`,
`@karume/models`) and the exporter are versioned in lockstep: one version number covers all of
them. While the project is at `0.x`, breaking changes may land in a minor or patch release; every
one of them is listed under **Breaking** below.

Entries describe user-visible changes only. Design rationale lives in `docs/decisions/`,
measurements in `docs/research/`.

## [Unreleased]

### Added

- The workbench's `irodori-preset-ab` entry takes the observation of Irodori's self A/B check — the step-1 latent of
  the practical preset `i8-a8` against its reference partner with the same weights and an empty session (`i8`), on the
  two cases of the check — through the public pipeline on the host's device, so it runs in a browser on another
  backend (Chrome on Metal or D3D12) as well as under Node + Dawn. Its record holds relRMS and max
  abs per case, measured with no band, and the verdict is `pass` when `i8-a8` repeats itself bit for bit, differs from
  the reference, stays finite and its `dit` runs take the integer dot-product route while the reference's do not.
  Parameters: `model` (`v4.1-small`, `v4-large` or `v4.1-small-mf`) and `case`.
- The workbench's `gemma4-draft-parity` entry runs the draft-parity check of the q4_0 QAT line's MTP drafter — its
  drafts, teacher-forced along the golden continuation, against the torch drafter's goldens — on the host's device,
  so 26B A4B, which the development machine's 12 GB GPU cannot hold, can be checked in Chrome on a GPU that holds it.
  The check is one implementation, the private package `@karume/gemma4-drafter-check`, which the QAT mirror e2e runs
  too. The verdict is `pass` when the drafts of the cases together match in at least 99% of the positions and no
  case's drafts are stuck. Parameters: `model` (`26b`, `12b`, `e4b` or `e2b`), `cases`, `fullStateStorage` (`f32`,
  the e2e's, or `f16`) and `source`. The goldens are read from the fetched test-asset root, which a local entry can
  now read as it reads `inputs/` (the dev server's `/test-assets/` route in a browser).

## [0.25.0] - 2026-12-01

### Breaking

- `@karume/runtime`: a Session given `linearCompute` or `attentionCompute` `"f16"` on a device without `shader-f16`
  runs that option as `"f32"` and warns once per device, instead of failing at construction with an `ExecutionError`;
  its kernels, pipeline keys and output are those of a Session given `"f32"`. The refusals stay:
  `linearCompute: "f16"` on int8, int4 or int2 weights and f16 attention on the states form fail on every device, with
  the same error at the first run. A linear's is judged at that run's plan step, before fusion, on every device (it
  was judged when the linear's kernel was built), so a linear a fused step would take is refused too.
- `@karume/models`: a preset's `gpuFeatures` is a request, not a requirement. A load given a shared `GpuContext`
  without `shader-f16`, for a preset or explicit settings that compute in f16, no longer fails at admission ("requires
  shader-f16, but it is not enabled on the passed GpuContext"): admission tells the switch once per device, before
  any weight part is fetched — the runtime's warning, which says how to re-acquire (`acquireGpu({ shaderF16: true })`)
  — and the load runs that compute as `"f32"`. A device the pipeline acquires itself asks for
  `acquireGpu({ shaderF16: "available" })`, so an adapter without the feature, or whose feature misses its
  known-answer run, gives a device without it instead of a `GpuFeatureError`; the switch is told right after the
  acquisition. A preset that declares `shaderF16` with nothing that needs it loads on such a device silently. The
  other switches of the same derivation are told at the same point (the int8 activations' emulated dot product on a
  device without dp4a, which a load used to tell at its first a8 Session). The declared `requiredLimits` stay a
  requirement: a GPU short of one is still refused before the weights are fetched.

- `@karume/models`: the explicit numerics settings of Gemma 4 (`gemma.Pipeline`, `gemma4QatMobile.Pipeline`), Anima and
  Irodori move under one option, `session`, of the type `SessionSettings` (exported from the barrel): the eight numerics
  options of the runtime's `SessionOptions` (`numerics`, `linearCompute`, `convCompute`, `attentionCompute`,
  `attentionScoreStorage`, `fullStateStorage`, `packedStaticQuantize`, `integerGemv`), the same type for every family,
  composed over the preset's `session` and judged on the receiving Sessions as before. The options of their own are
  removed (Gemma: `numerics`, `linearCompute`, `packedStaticQuantize`, `integerGemv`, `fullStateStorage`; Anima:
  `linearCompute`, `numerics`, `attentionCompute`, `attentionScoreStorage`; Irodori: `linearCompute`, `numerics`), and
  one still given beside `session` is refused with a `ModelInputError` naming `session.<key>` before anything is
  fetched; so are a `session` that is not a plain object and a key of it that is not a setting. The caller's `session`
  is read once, into a copy every later step reads. Gemma's `fullStateStorage` is now composed and judged with the
  other settings, so its refusal names the quant like theirs (`gemma.Pipeline.fromPretrained: quant 'i4':
  fullStateStorage "f16" cannot run on 'model': …`).

  ```ts
  // before
  gemma.Pipeline.fromPretrained(gemma.SOURCES["gemma4-qat"], { numerics: { level: "reorder" }, fullStateStorage: "f16" });
  anima.Pipeline.fromPretrained(anima.SOURCES.anima, { linearCompute: "f32", attentionCompute: "f32" });
  irodori.Pipeline.fromPretrained(irodori.SOURCES["irodori-v4.1-small"], { linearCompute: "a8" });
  // after
  gemma.Pipeline.fromPretrained(gemma.SOURCES["gemma4-qat"], {
    session: { numerics: { level: "reorder" }, fullStateStorage: "f16" },
  });
  anima.Pipeline.fromPretrained(anima.SOURCES.anima, {
    session: { linearCompute: "f32", attentionCompute: "f32" },
  });
  irodori.Pipeline.fromPretrained(irodori.SOURCES["irodori-v4.1-small"], {
    session: { linearCompute: "a8" },
  });
  ```

  The same holds for `fromAssets`, Anima's `fromSingleFile` and `gemma4QatMobile.Pipeline` (`{ session: {
  integerGemv: true } }`).
- `@karume/models`: every pipeline judges its quant's `session` and the explicit options on the graphs of the
  Sessions that receive them (part 0 of each component, before any weight part is fetched), in place of a table per
  family of the keys it accepts. A value a receiving Session cannot run — `linearCompute: "f16"` on int8 or int4
  weights, an a8 attention with a mask — is refused there instead of at the first run after the upload; a value none
  of them has a place for (`linearCompute: "a8"` on float weights, `packedStaticQuantize` on a graph without its
  pairing) is refused instead of running with no effect; a reference value (`"f32"`, `false`) and `numerics` are
  accepted everywhere. Keys a family refused before are accepted where its graphs have a place, for example
  `numerics` on Anima and Irodori, `linearCompute: "a8"` on Gemma 4's int4 targets and int8 drafters and on umT5,
  `"f16"` on BiRefNet, Depth Anything and SigLIP2. The judgement is on the Sessions the load builds: on Gemma 4's
  presets with a float target, `linearCompute: "a8"` is accepted only under `speculative` (the int8 drafter takes it)
  and `"f16"` only without it. Every distributed preset is accepted as before, on a default load and with every
  component. A refusal names the
  key, the value, the component and the reason (`linearCompute "f16" cannot run on 'transformer': …`, `… has no effect: no op
  of 'dit' takes it at any input shape`), and keeps its type by origin: an `Error` when the refused key's value is the
  declaration's, whatever else the caller set, a `ModelInputError` when the caller set it. A declared value the
  receiving graphs cannot take is refused also when an explicit value replaces it, as the tables refused a declared key.

### Added

- `@karume/runtime`: `deviceSwitches(options, device)` says which options a Session would run on a device that lacks a
  feature a requested value needs — `linearCompute` / `attentionCompute` `"f16"` without `shader-f16` run as `"f32"`,
  and `"a8"` without the WGSL dp4a language feature runs its integer dot product emulated — with each switch's warning
  and the options it switches (`DeviceSwitch.switched`).
  `device` is `DeviceFacts`, plain data read from a `GpuContext` with `deviceFacts(gpu)` (its feature lists are arrays
  of strings, so it goes through JSON as it is). `applyDeviceSwitches(gpu,
  options)` derives them on a `GpuContext` and warns once per device and switch.
- `@karume/runtime`: `SessionDiagnostics.deviceSwitches` lists the device switches a Session's construction made (key,
  switched options and warning), also when the once-per-device warning was already given by an earlier Session or an
  admission on the device and nothing is printed for this one; empty when nothing switched. The online attention's
  fallback is not listed (it shows in the pipeline keys).
- `@karume/runtime`: `acquireGpu({ shaderF16: "available" })` requests `shader-f16` only when the adapter lists it, and
  acquires the device without it otherwise, without an error. When the feature's known-answer run misses on a device
  that was granted it, the device is acquired again without it and the miss is warned once, as with
  `subgroups: "available"`; f16 compute on such a device runs as `"f32"` with the device switch's warning.
  `shaderF16: true`, `false` and an omitted `shaderF16` behave as before; a value outside the type (a JavaScript
  caller's typo) now fails with a `GpuFeatureError` instead of meaning "not requested".
- `@karume/runtime`: `deviceReport(graph, options, device)` says what a Session given `options` on `graph` runs on a
  device with the facts `device`, from those facts and the graph's declaration alone (no GPU, no weight): the options
  it runs and their switches, how each online attention runs (`"sg32"`, `"wg"`, or `"three-dispatch"` with the warning
  a Session gives), the device features its kernels use where the device has them (`"subgroups"`,
  `"packed_4x8_integer_dot_product"`) and whether the attention canary decides part of its a8 attention (types
  `DeviceReport`, `OnlineAttentionRun`, `DeviceFeatureUse`). Every part is the function Session construction calls on
  the same facts.
- `@karume/models`: every class's `sessionSettingChoices` takes `device` (`DeviceFacts` — `deviceFacts(gpu)` of
  `@karume/runtime`, or facts given by hand): each verdict then carries `device`, per receiving Session what a load
  given that value would run on that device — the settings that switch, to what, and with the warning the Session
  gives (`linearCompute: "f16"` → `"f32"` without `shader-f16`), how its online attentions run, the device features its kernels use where the device
  has them, and whether the attention canary decides part of it (types `SessionSettingDeviceReport`,
  `SessionSettingSwitch`). The query still requests no adapter; without `device` the answer is unchanged. A `device`
  not of the `DeviceFacts` shape is refused with a `ModelInputError` before anything is fetched.
  `requiresFeatures` names the features a value needs to run as requested — without them it switches.
- `@karume/runtime/tune`: the GEMV sweep times the device table's choices too (the profile its device resolves to, at
  `exact` and at `reorder`), in every candidate set and whatever a narrowing, the quick look or the case's M = 1 group
  says, and every reference once more after the rounds (a reference row's `retimedPerDispatch`, or `retimingUnread` —
  `clamped` or `zero` — where that pass read no time, which the derivation reads as no evidence); a summary names the
  table's choices (`table`), and the record states its class by its summaries (`steadiness`: `steady`, `unsteady` or
  `unclassified`, from `gemvSteadiness`) and, when the caller gives one, its session (`session`: a random id made once
  per page load or process with `gemvSweepSession`, and the time since its start). All these fields are optional, so the
  record stays `karume-gemv-sweep/4` and the records taken before them read as they did. The numbers of the rule they
  serve are exported with it (`GEMV_MARGIN`, `GEMV_LOWEST_MARGIN`, `GEMV_STEADY_MIN_GROUPS`, `GEMV_STEADY_MAX_SHARE`,
  `GEMV_STEADY_GROUP_SPREAD`, `GEMV_MIN_PASS_MS`, `gemvRoundsGap`, `gemvBreakEven`), with how the derivation reads a
  record by its class and timing (`gemvRecordReading`, `gemvTimingRefusal`, `GemvRecordTiming`), which the benchmark
  page shares. The workbench and the benchmark page make the session when they start.
- `@karume/runtime/tune`: the GEMV sweep's `explore` candidate set (`runGemvSweep({ candidateSet: "explore" })`), a
  short run of `full`'s row counts. Twelve sentinel cases of the whole case table (`gemvSentinels`,
  `GEMV_SENTINEL_COUNT`: the case nearest to all, then again and again the one farthest from those chosen —
  `gemvCaseDistance`) are measured first with every candidate; every other case measures at M = 1 the references, the
  winners of its nearest sentinel of the same storage — of the sequential variants and of the plain or staged rows,
  the fastest and every other one at least ×1.10 faster than the class's reference there (the default's choice at
  `exact`, the baseline, and at `reorder`) — and their grid
  neighbours (`gemvExploreSelection`, `gemvGridNeighbours`; every candidate when no sentinel of its storage has a
  winner), and at 4 and 8 rows the three fastest adoptable rows of its own M = 1 group. Its quick-look margin is ×1.10
  (`EXPLORE_QUICK_LOOK_MARGIN`; `gemvSweepQuickLookMargin` gives a set's margin), except that at 4 and 8 rows it does
  not screen out one of those rows while a row-blocked form of its lanes goes on: the derivation reads a row block
  against it. A caller that sweeps one case per call measures in `gemvExploreOrder` and hands the sentinels earlier
  calls measured in as `GemvSweepOptions.sentinelEvidence` (`gemvSweepExploreEvidence` reads them from a record;
  types `GemvExploreEvidence`, `GemvExploreRow`). Replayed on recorded sweeps it halves the time in the groups and
  leaves the derivation's decisions unchanged on an RTX 5070 Ti and nearly unchanged on an Apple M2; replayed on an
  RTX 3080 Ti's two `full` records, with the sentinels' rows taken from those records or from two `explore` runs of
  the device, it leaves 9 of 214 decisions different, 7 of them adoptions faster than what the full records keep. Its
  record is a `karume-gemv-sweep/4` record with rows only of the kernels it measured, which
  `deriveLinearGemvChoices` reads by its usual rules; `planGemvMeasurements` counts only its timed rows.
- `@karume/runtime/tune`: the geometry sweep's `explore` candidate set (`runGeometrySweep({ candidateSet: "explore"
  })`): `full`'s candidates on its case table, measured class by class (`geometryExploreOrder`; the class of a case is
  `geometryCaseClass`, type `GeometryCaseClass` — the profile field the derivation reads it in). A candidate that a
  case of the class screened out, failed, found not identical to the default or timed below ×1 the default
  (`EXPLORE_KEEP_SPEEDUP`) is not measured in the later cases of the class: its row there is a skipped row
  (`skipped: true`, the geometry's identity only). A caller that sweeps one case per call hands the earlier calls' rows
  in as `GeometrySweepOptions.exploreEvidence`. On two `full` records of an RTX 5070 Ti it would have timed 1,439 and
  1,443 candidate rows where `full` timed 3,278 and 3,279 (about 58 % less time in the cases), and the derivation
  adopts the same eleven fields from them. The record is `karume-geometry-sweep/4` with `full`'s case-set versions
  and default fingerprints; its `candidateKernels` leaves the skipped rows out.
- `@karume/runtime/tune`: both sweeps report, besides their status lines, a `plan` event when a case starts and a
  `step` event per unit of its measurement (a phase and its done / total), for a two-level progress display (types
  `GemvSweepPhase`, `GemvSweepPlannedRowCount`, `GemvSweepStep`, `GeometrySweepPhase`, `GeometrySweepPlannedCase`,
  `GeometrySweepStep`).
- `@karume/runtime/tune`: what the derivations read in one record, for a reader that wants to know what a record could
  bring before a table is derived. GEMV: `GEMV_MIN_SPEEDUP` (×1.10), `gemvGroupRole` (type `GemvGroupRole`: what a
  class's kernels at a row count are read for), `gemvTableCandidate` (a row a table can hold), `gemvClassReference`
  (the kernel a class is read against — the current default profile's choice), `gemvReferenceRefusal` (type
  `GemvReferenceRefusal`: why a group's row of it is no reference) and `gemvRowReading` (type `GemvRowReading`: how a
  row reads against the reference's time). Geometry: `GEOMETRY_MIN_SPEEDUP` (×1.05, the default of `minSpeedup`),
  `geometryCaseExclusion` and `geometryRowExclusion` (why a case, or one candidate's observation of it, is dropped from
  a record's ratio material) and `geometryTimestampQuantum` (the record's rounding step). The derivations use these
  same functions, so the results of `deriveLinearGemvChoices` and `deriveGeometryProfile` do not change.
- The benchmark app (`apps/benchmark`, private): a small static page an outside collaborator opens to run the two
  sweeps' `explore` sets on their own GPU — one case per call, with no idle time between cases unless the URL sets
  one (`?idleSeconds=`), two progress bars, the time left and the patterns found so far — and that leaves one file
  (`karume-benchmark/1`) to send back;
  `node apps/benchmark/unpack.ts` writes its records where the workbench would have. The workbench and the app share
  the sweeps' plans, runs and merged records through the private package `@karume/sweep-app-support`; the workbench's
  `gemv-sweep` and `geometry-sweep` entries take `candidateSet=explore`. The `gemv-sweep` entry idles before no
  case with `explore` unless `idleSeconds` is given (10 s with the other sets, and in `geometry-sweep`): on an RTX
  3080 Ti two explore runs without idle time took a third less time, and the derivation from them differed from that of
  two runs with 10 s on 28 of 216 decisions, where two pairs each mixing one run of either kind differed on 30.
- `karume-gemma4` (regular Gemma 4 E4B): E4B ships Google's MTP drafter (`google/gemma-4-E4B-it-assistant`, stored
  int8) as its `drafter` role, so `speculative` works on E4B as it does on E2B; the output is the plain decode's.
- `karume-gemma4-qat` (Gemma 4 26B A4B): 26B ships Google's QAT MTP drafter (`google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant`, its
  weights on their own int4 grid, borrowing 26B's key/value states and embedding table) as its `drafter` role, so
  `speculative` works with every expert resident; `expertCache` still refuses `speculative`. The speed sentence of
  26B's `i4-fast` now says it is of the decode without the drafter.
- `@karume/runtime`: a geometry profile may carry the grid-fill rule of the GEMM (`gemmGrid`, type `GemmGridRule`): a
  ladder of tiles walked by the dispatch grid's workgroup count, which in such a table replaces the row-count buckets
  of linear, matmul and bmm; a GEMM with a zero dimension (a zero-element tensor's) takes
  the row-count bucket of M under the rule too. A table injected with `acquireGpu({ geometryProfile })` may
  carry it, and `parseGeometryProfileJson` of `@karume/runtime/tune` reads it. The default profile carries none, and
  of the built-in tables only `nvidia-ampere` does (below).
- `@karume/runtime/tune`: the geometry sweep's `grid` candidate set (`runGeometrySweep({ candidateSet: "grid" })`):
  the grid-fill rule's ladder of five tiles, each also with the skeleton forms where a case's kernel takes them, and
  every built-in table's own tile of a case's row count, on 33 linears and bmms of the default presets
  (`geometrySweepCases("grid")`, weights in f32, f16, bf16 and int4 as the presets store them), timed in interleaved
  palindrome rounds at one reps per case, with no quick look (a margin other than 0 is refused) and no re-measurement
  of the default. The record stays `karume-geometry-sweep/4`; `deriveGeometryProfile` refuses it. The sweep's
  linear cases may now carry bf16 weights. The workbench's `geometry-sweep` entry takes `candidateSet=grid` and
  summarises each tile against the case's default by the median of its per-round ratios.
- `@karume/runtime/tune`: `deriveGemmGrid` derives the grid-fill rule's two workgroup counts for a table from its
  device's grid records, with the ladder (`GEMM_GRID_LADDER`), the K floor and the padding bound the code fixes and
  the pairs it tries (`GEMM_GRID_LARGEST_MIN_WORKGROUPS`, `GEMM_GRID_MIN_WORKGROUPS`): a pair qualifies when its tile
  is identical to the default on every case, not slower than the table's tile beyond `1 ÷ (×1.065 × the two rows'
  gaps)` in any reading (a steady record alone, any other beside a second), and gains at least ×1.05 on the
  census-weighted total; none qualifying, the table carries no field. Each step of the ladder first takes the
  skeleton form that, on every case whose kernel takes it, is identical to the default and not slower than the plain
  tile in any reading, with the largest geometric-mean gain of at least the same ×1.05, or stays plain; the derivation states each
  step's verdict (`steps`, types `GemmGridStepVerdict` and `GemmGridFormVerdict`); the pairs are weighed over that
  ladder and over the plain ladder, which is always a candidate, and the field is written over the one whose best
  qualifying pair has the lower weighted time (the plain one on a tie — `writtenWithForms` says which). A tile is named as the case's kernel runs it (a form where the kernel takes none names the plain tile), so a
  table with forms or a tile off the ladder is derived from grid records that time its tiles. The generator takes the
  records with `--grid-records`.
- `@karume/runtime`: `sessionOptionApplicability(graph, residency, options, lender?)` (types `ApplicabilityKey`,
  `OptionApplicability`), the admission check of upper layers. For each named numerics option of `SessionOptions` set
  to a value other than its reference value, it returns from a graph's declaration and `planWeightResidency` alone —
  no device, no weight byte — how many ops the value selects a kernel for at some binding (`places`) and why the
  graph cannot run the value at all (`refusal`), with the predicates execution uses. A graph that borrows weights is
  judged with its lender's graph (`lender`). A graph the packed pairing cannot be planned on at a sampled binding gives
  a refusal naming the binding.
- `@karume/runtime`: `SESSION_OPTION_VALUES`, the values each string-valued named approximation of `SessionOptions`
  accepts (`linearCompute`, `convCompute`, `attentionCompute`, `attentionScoreStorage`, `fullStateStorage`), the
  reference value first — a frozen view of the sets `sessionOptionsViolation` checks, which `@karume/models` reads in
  place of its own copy.
- `@karume/runtime`: `memoizedOptionApplicability()`, a `sessionOptionApplicability` for a caller that judges many
  option sets on the same graphs: the same judgements, with the plans of the packed pairing (they read a graph alone)
  and the pairing under each set of fusion knobs kept across its calls, by the returned function. The per-preset query
  of `@karume/models` judges with it; `sessionOptionApplicability` plans each pairing binding once per call (it
  planned it once per geometry profile).
- `@karume/models`: `sessionSettingChoices(ref, options)` on every class that has `fromPretrained` — which values of
  each Session setting one preset accepts, answered without a GPU from the manifest, part 0 of the components the load
  opens and the assets admission reads (no weight part is fetched, no adapter is requested), with the same load shape
  and admission as `fromPretrained`. Its options are the preset, what decides which Sessions a load opens (Gemma 4's
  `speculative` and `vision`, EmbeddingGemma's `vision` and `audio`, Wan's `textEncoder`), `components` and the fetch
  knobs (each family's `SessionSettingChoicesOptions`, over the shared `SessionSettingChoicesFetchOptions`); `session`
  and the settings themselves are refused with a `ModelInputError` (the query judges the declaration with one setting at
  a time). The answer, plain data (`SessionSettingChoices`, `SessionSettingReceiver`, `SessionSettingChoice`,
  `SessionSettingVerdict`, and `GpuFeatureName` for the features a value requires), names the preset, its declaration
  and the receiving Sessions, and for each setting but `numerics` and each value of
  the runtime's vocabulary the verdict of the declaration with that one setting set — accepted, or refused with the text
  admission gives —, the places per Session, the settings a value is judged with (`attentionScoreStorage: "none"` with
  `attentionCompute: "a8"`; the packed activations with linear at `reorder`), and the device features its composed
  settings require (`shader-f16` for an f16 compute, one the declared settings leave in place included; the preset's
  declared `gpuFeatures` are not part of it). `numerics` has no verdict (a level admits strategies and demands none); a
  device's switches are not reported.

  ```ts
  const choices = await gemma.Pipeline.sessionSettingChoices(gemma.SOURCES["gemma4-qat"], {
    model: "e2b",
    quant: "i4-fast",
    speculative: {},
  });
  // choices.settings[0] — { key: "linearCompute", values: [{ value: "f32", accepted: true, … }, …] }
  ```

### Changed

- `@karume/runtime`: when the attention canary finds both the dot4I8Packed and the emulated integer attention outside
  the band of the known answer, a Session with `attentionCompute: "a8"` runs that attention as `"f32"` (and
  `attentionScoreStorage: "none"` as `"f32"`) with one warning per device, instead of failing with a
  `GpuFeatureError`; its kernels, keys and output are those of a Session given those values, and a8 with a mask, a band
  or GQA is still refused. A device whose dot4I8Packed misses the known answer while the emulation matches it now warns
  once that a8 attention runs emulated. `runAttentionRouteBench` (`@karume/runtime/tune`) still fails with a
  `GpuFeatureError` on such a device: there is no integer route to time.
- `@karume/runtime`: a Session with `attentionScoreStorage: "none"` warns once per device when an attention the online
  kernel takes (head depth 64 or 128) runs the three a8 dispatches with S in f32 because the device holds neither of
  the kernel's forms (at depth 128: less than 35,328 B of workgroup storage without usable subgroups, as on 32 KiB
  devices, or less than 31,232 B with them). The route does not change. A depth the kernel does not take still falls back silently, and the
  workgroup-memory form replacing the subgroup form (identical output) is still told only by the pipeline key.
- `@karume/runtime/tune`: `deriveLinearGemvChoices` adopts from one steady record. A record is steady when at least 20
  of its groups have a baseline spread and at most 20 % of those spread beyond ×1.05 (`gemvSteadiness`). A shape a
  steady record measured is decided by the rule of one steady record: at M = 1 a candidate's gain over the default's
  choice in the same group must clear margin × its gap × the reference's gap (a row's gap: its second-smallest round
  ÷ its smallest; the margin `DeriveLinearGemvOptions.margin`, ×1.065 by default) in every steady record that times
  it, a pass under 20 ms or a reference re-timed beyond that bar being no evidence; its row is not slower than the
  default's choice at 4 and 8 rows in the same record; a row block clears the bar over the row's own kernel at one row
  count; and the table's choice stays unless beaten by the bar in the same group. Any other shape is decided by the
  earlier rule of two records. The field is now the table's choices with the derived ones in place (a shape no record
  measured keeps the table's choice, and so does a decision of the rule of two records that fewer than two records
  are evidence for — a lone unsteady record no longer writes the default's choices back). A decision carries its evidence (every candidate timed at M = 1 with its gain,
  gaps, check and break-even margin, and its row's kernels under each row block), and
  `redecideLinearGemvChoices(derivation, margin)` decides it again under another margin from the output alone and
  lists what changes; `decideOneRecord` is the rule itself. The result's `rule` names every number of both rules, and
  a record's provenance its class. `planGemvMeasurements` counts by the rule the derivation
  takes for each decision: where a steady record timed the case at M = 1 only a steady record fills a gap
  (`missingSteady`, which the generator's `--gemv-plan` lists apart and puts in no batch step), elsewhere two records. The generator's header
  states both rules; its `--gemv-margin` sets the margin (a usage error where the API refuses it, `gemvMarginOf`, now
  exported; a warning below ×1.03), and its GEMV verdict lines end with the decisions that change at ×1.03. **Breaking** (tune surface): `LinearGemvDerivation.rule` holds more fields, a decision has `path`
  and, under the new rule, `tableChoice` and `evidence`.
- `@karume/runtime`: the embedded tables `apple-m5` and `apple-metal-3` hold GEMV choices derived again by the rule
  of one steady record at ×1.065 from the GEMV records their headers cite, every choice they held kept: `apple-m5`
  adds two sequential exceptions (int4 `12288 × 1536`, int8 `256 × 2560`); `apple-metal-3` adds five (int4, int8 and
  int2), gives two bf16 exceptions another variant (`6144 × 1536` and `4096 × 2560`, `c128u16`) and moves four int4
  g32 parallel rows from a row block of 4 to 2. A sequential variant and a row block write the words of the choice
  they replace, so no Session's numbers change on those adapters. `nvidia-ampere` is unchanged (its records are
  unsteady, so the rule of two records gives its field back); `nvidia-blackwell` is derived again in its own entry
  (below).
- `@karume/runtime`: the embedded table `nvidia-ampere` carries the grid-fill rule of the GEMM, (128, 48) over the
  code's ladder with its largest step in the skeleton form `tas-tb-un`, derived from two grid records of the
  RTX 3080 Ti that time the ladder's forms; its tile families and GEMV choices are unchanged.
  On an adapter it matches, linear, matmul and bmm take the tile the dispatch grid's workgroup count picks instead
  of the row-count bucket's (a census-weighted ×0.926 of the GEMM time over the grid set's 33 cases on the RTX
  3080 Ti, kernel time only), with the same output words; a Session compiles more distinct tiles at first use. The
  table matches every Ampere adapter by vendor and architecture, so a smaller Ampere GPU runs integers measured on the
  RTX 3080 Ti.
- `@karume/runtime`: the embedded table `nvidia-blackwell` holds GEMV choices derived again by the rule of one steady
  record at ×1.065 from the 84 GEMV records its header cited and one steady record of the RTX 5070 Ti of 2026-11-27,
  every choice it held kept: it adds 12 sequential exceptions (11 int4 shapes and int8 `256 × 5120`), gives bf16
  `4096 × 1536` `c16u16` in place of `c16u8`, adds five parallel rows — the int4 g32 output heads `262144 × 1536`
  and `262144 × 2560` of E2B and E4B q4_0 QAT and `262144 × 1024` of the 12B and 26B A4B drafters, the int8
  `256 × 5120` of the E4B drafter and `262144 × 256` of the E2B and E4B drafters — and sets or moves 23 row blocks (19 rows without one
  take one, four go from 4 to 8). A sequential variant and a row block write the words of the choice they replace;
  with linear at `reorder`, a Session on a Blackwell adapter adds in another order on the five new rows' shapes,
  inside the band of `linear`.
- The benchmark app (private): the GEMV patterns are counted by the rule of one steady record
  (`gemvSteadyReading` of `@karume/runtime/tune`: a candidate's row against the reference's row of the same group,
  and against the device table's choice where the record names it, as the derivation keeps a table's choice),
  at ×1.065 and at ×1.03 side by side, beside the run's class as the derivation will read the record
  (`gemvRecordReading`: rounded or missing GPU timestamps are no evidence, however steady) — steady in ns, "this run
  alone is enough for a table";
  unsteady, "please run the page once more at another time"; too few groups so far —, and a note after an unsteady
  run asks for a second one. `unpack.ts` says beside the file it writes how the derivation will read each GEMV
  record (the same test). The GEMV priors of
  the time left are 29 and 17 s (were 27 and 15: the re-timing, the ×1.03 carry, the explore set's prediction at ×1.03
  and a device table's choices add 5.5 and 8.4 % on average over four devices); a run of the two `explore` sets
  takes about 1 h 12 min.
- The benchmark app (private): the default run gains the geometry sweep's `grid` set — the GEMM tile ladder, its 33
  cases at 5 rounds — after the two `explore` sets, with a checkbox of its own; its record is the workbench's
  `geometry-sweep` record of that set, which the generator's `--grid-records` reads. The page says after the run, and
  `unpack.ts` beside the file, when its GPU timestamps were rounded or missing (that derivation refuses them). A grid
  case's prior is 37 s (two 7-round workbench records of the set, with its forms and tables' tiles, on an RTX 3080 Ti,
  less two rounds); a run of the defaults takes about 1 h 32 min. Two records of one file that would take one name get
  the workbench's `-1` suffix from `unpack.ts`.
- `@karume/runtime/tune`: the GEMV sweep's `explore` set predicts, of a sentinel's rows, every one at least ×1.03
  (`GEMV_LOWEST_MARGIN`) faster than the default's choice there (was ×1.10), so that one steady explore record holds
  the rows a re-decision of the derivation at ×1.03 reads; on the four devices' records the other cases' timed passes
  grow by 0.6 to 7.5 %.
- `@karume/runtime/tune`: at 4 and 8 rows the GEMV sweep carries on every reorder candidate at least ×1.03 faster than
  the default's choice at M = 1 in a steady group (was ×1.10), so that a record holds what a derivation of one steady
  record — and its re-decision at ×1.03 — reads there.
- `@karume/runtime/tune`: in every set of the GEMV sweep, the quick look's bar of a class comes only from kernels
  the derivation can adopt — their check, read right after the quick look, held, and no subgroup form (no table row
  holds one). A kernel whose check fails no longer screens out the true best.
- `@karume/runtime/tune`: in every set of the GEMV sweep, not only `explore`, the quick look at 4 and 8 rows does not
  screen out a measured plain or staged row (other than the default's choice at `reorder` at M = 1) while a
  row-blocked form of its lanes goes on: the derivation reads a row block against that unblocked kernel. On an RTX
  3080 Ti's two `full` records the ×1.25 margin had screened such bases out, so at least nine int4 g32 shapes could
  not adopt a row-blocked form the same records time 21 to 33 % faster than the default. Each set keeps its own
  margin; the record format does not change.
- `@karume/runtime/tune`: the GEMV sweep's warm start of a row count that follows one of the same case that timed a
  kernel spends no least load (`WARM_START_LOADED_MIN_NS`, none): the device is under load already, and three
  agreeing passes end it. The case's first row count keeps the 1 s. On an RTX 3080 Ti an `explore` run without idle
  time now takes about 36 min (was about 40 min), and the derivation's decisions moved within the repeat noise. The
  record states the floor as `settings.warmStart.loadedMinNs`; the format stays `karume-gemv-sweep/4` (no reader
  needs the field).
- `@karume/runtime/tune`: the GEMV sweep's case table has the two shapes of 26B A4B's QAT MTP drafter that 12B's
  drafter does not share — `pre_projection` (i4 g32, n 1024, k 5632) and `post_projection` (n 2816, k 1024) —, 118
  cases in all (was 116). The drafter's other shapes are 12B's drafter's cases, now labelled for both. The `explore`
  set's twelve sentinels stay the same cases.
- `@karume/runtime`: the memory estimate counts a linear's node temporaries from the dispatch program execution
  builds, which it builds only for a linear that has such temporaries — the a8 linear's quantized activations and
  scales (the same numbers as before); every other linear is counted as before. An a8 linear on a per-channel int8
  weight whose `k` passes the i32 reduction guard now fails the estimate with execution's message, where the estimate
  returned a number and the Session failed at its first run.
- `@karume/runtime`: the estimate also fails, with execution's class and message, on a linear the selection refuses
  for its weight's storage (`linearCompute` `"a8"` or `"f16"` on int2 weights, `"f16"` on int8 or int4 weights), where
  it returned a number. An int4 linear under `linearCompute: "a8"` with more than 2³² − 1 weight elements, or with a
  group past the w4a8 guard, fails with `ExecutionError` naming the rule when its program is built (was a
  `CodegenError` from the kernel's params).
- `@karume/models`: Gemma 4 hands every resolved quant setting (each key of the manifest vocabulary) to its target and
  drafter Sessions and their estimates; `linearCompute` from a quant reaches them now. MOSS-Image refuses again, before
  the weights are fetched, a quant whose `session` its DiT pair cannot run.
- `@karume/models`: Gemma 4 refuses an explicit `session.fullStateStorage: "f16"` its graphs cannot hold (a full slot of
  odd static depth) at admission, before any weight part is fetched, with a `ModelInputError` naming the quant and the
  component (`gemma.Pipeline.fromPretrained: quant 'i4': fullStateStorage "f16" cannot run on 'model': …`); it failed at
  Session construction, after the upload.
- `@karume/models`: every `SOURCES` entry pins its repository's commit of this release (nineteen repositories). All
  nineteen carry the model cards and notices rewritten since 0.24.0 (a common order of sections, each upstream
  statement cited at a pinned commit, dated measurement notes in place of measured preset descriptions, and how to
  query a preset's session settings); `karume-depth-anything-v2`'s card cites the upstream cards for the licence of
  Base and Large, and `karume-birefnet-hr`'s cites the terms of use of DIS5K. `karume-gemma4` holds E4B's drafter and
  `karume-gemma4-qat` 26B's. The manifests of the four Irodori repositories, `karume-gemma4` and
  `karume-gemma4-qat-mobile` were rebuilt by this version's exporter with every weight part unchanged; those of
  `karume-sbv2-jvnv` and `karume-wan2.2` keep their earlier build, with the presets' labels and descriptions replaced.

## [0.24.0] - 2026-11-25

### Breaking

- `@karume/runtime/tune`: `deriveLinearGemvChoices` and `planGemvMeasurements` read GEMV sweep records by two other
  evidence rules. A group (a record's case at one row count) is current when its case is the current runtime's; the
  default profile's choices the record names no longer decide it, so a record made under older default choices
  stands wherever it timed the kernels the current default runs. A candidate is read against that kernel for its
  class (the choice at `exact` for the identical class, at `reorder` for the reorder class), and a group whose row of
  it is missing, failed, untimed or not current — or, for the identical class, neither the record's baseline nor
  shown to write its words — is no evidence for that class. The reference's time is its fastest over the records,
  read only when a second record repeats it within ×1.10; the baseline's spread (`baselineSpread`, still recorded by
  the sweep) is no longer read, so no group is unsteady. A failure or a failed check in a current group still rules a
  candidate out. The result changes shape: `LinearGemvDerivation.rule` is `{ minSpeedup, referenceRepeat }` (was
  `{ minSpeedup, steadySpread }`), `LinearGemvRecordGroups` is `{ current, stale, withoutReference: { exact, reorder },
  staleRows }` (was `{ current, unsteady, stale, staleRows }`), and `LinearGemvStaleGroup` has no `cause` (only a
  group whose case is not current is stale). The plan lists, at a case and row count where a reference's fastest
  time is not repeated, every candidate read against it, and no candidate whose reference the sweep does not measure.
- `@karume/runtime`: a table's `provenance` names its adapters in one of two forms — `adapter` (one adapter, a
  measured table, as before) or `adapters` (two or more, a shared table) — so the type of `GeometryProfile`'s
  `provenance.adapter` is optional; code that reads it narrows on `provenance.adapters === undefined` first. Every
  table saved before keeps the `adapter` form, and `parseGeometryProfileJson` reads both.
- `@karume/models`: the vowel detector is removed — the subpath `@karume/models/vowel-detector` (`Pipeline`,
  `Assets`, `FromPretrainedOptions`, `PipelineOptions`, `Result`, `LabSegment` and its re-export of `ModelInputError`)
  and the barrel namespace `vowelDetector`. Its distribution was never published. `ModelInputError` and `decodeWav`
  stay in the barrel; the `gru_scan` / `gru_scan_reverse` ops stay in `@karume/runtime`.
- `@karume/models/wan`: the Wan2.1 T2V 1.3B class `Pipeline` (pipeline `wan/1`) is removed, and with it
  `wan.Pipeline` in the barrel. Its distribution `karume-wan2.1` was never published. `Ti2vPipeline` (Wan2.2 TI2V
  5B, pipeline `wan-ti2v/1`) and the public types it uses (`GenerateRequest`, `GenerateEvent`, `GeneratedVideo`,
  `LatentSnapshot`, `PipelineOptions`, `FromPretrainedOptions`, `Assets`, `RunComponent`) stay unchanged.

### Added

- `@karume/models/embeddinggemma` (barrel namespace `embeddinggemma`): sentence embeddings with the EmbeddingGemma
  family, today the text model of EmbeddingGemma 2 (pipeline `embeddinggemma/1`), published as
  `hdae/karume-embeddinggemma-2` (`embeddinggemma.SOURCES["embeddinggemma-2"]`). `Pipeline.fromPretrained` / `fromAssets` build it with one resident
  Session; `embed(input, { prompt, dimension, signal })` returns a unit vector (`Float32Array`). `input` is a string
  or an array of `EmbedContentPart`s (text parts, concatenated in order; image parts with `vision: true` and audio parts with `audio: true` — the next entries); `prompt` names a prompt of the
  manifest (`"query"`, `"document"`, …) whose prefix goes before the text; `dimension` is one of the declared widths
  (768 / 512 / 256 / 128 — a shorter one is the leading slice re-normalised). A `ModelInputError` refuses, before the
  GPU, an empty part list, a part of another type, an unknown prompt or width, a text whose tokens include an image,
  audio or video placeholder, a sequence over the limit (8,192 tokens with `<bos>` and `<eos>`, upstream's context;
  nothing is truncated), and a sequence longer than the device runs: the graph's largest intermediate (49,152 B per
  token for EmbeddingGemma 2) must fit one storage buffer, so a device that binds 256 MiB runs at most 5,461 tokens,
  and the message names both limits. The Session computes the attention scores in row blocks of at most 128 MiB,
  bit-identical to one block (at 8,192 tokens its plan holds 944 MiB of intermediates on an RTX 3080 Ti instead of
  1,648 MiB). `tokenize(input, { prompt })` returns, synchronously and without the GPU, the token ids (`Int32Array`)
  `embed` would run for the same input and prompt; it refuses the same unreadable inputs and unknown prompts, but
  returns a sequence over the limit or one holding a placeholder id, so the count can be shown before `embed` refuses
  it. The local distribution carries two presets, both with f32 compute: `bf16`, the default (the checkpoint's own
  weights), and `i8` (the token table and every linear layer stored as per-row int8 — a 309 MiB container against
  565 MiB; it needs no buffer or binding size above the WebGPU default, which holds up to 2,730 tokens); `quant` picks one.
  Also exported: `EmbedOptions`, `TokenizeOptions`, `PipelineOptions`, `FromPretrainedOptions`, `Assets` and
  `ModelInputError`.
- `@karume/models/embeddinggemma`: image input. `PipelineOptions.vision: true` (the option of `gemma.Pipeline`'s image
  embedder) also fetches the distribution's vision tower (the weights role `vision`, in the storage the preset gives
  the text tower: the checkpoint's bf16 values in `bf16`, about 320 MiB, per-row int8 in `i8`, about 161 MiB) and
  opens its Session; `embed` and `tokenize` then take image parts
  `{ type: "image", image }` beside text parts, `image` decoded RGB8 pixels (`Rgb8Image`, now exported by the subpath too).
  An input is upstream's sentence-transformers sequence — `<bos>`, each run of adjacent text (the prompt's prefix in front)
  tokenized as one string, each image as `<|image>`, its 139 to 280 soft tokens (from its size alone, at upstream's
  default budget of 280) and `<image|>`, `<eos>` — and an image counts its soft tokens and two markers toward the token
  limits; `tokenize` returns the soft rows as the image placeholder id. Without `vision: true` an image part is refused
  with a `ModelInputError` that says so, nothing of the tower is fetched, and a text call is unchanged. The manifest's
  `pipelineConfig` gains the optional `vision` (the shape of `gemma.Pipeline`'s); `onRunDiagnostics` still reports the
  text graph's runs only.
- `@karume/models/embeddinggemma`: audio input. `PipelineOptions.audio: true` also fetches the distribution's audio
  tower (the weights role `audio`, likewise: bf16 in `bf16`, about 560 MiB, per-row int8 in `i8` with its two
  subsampling convolutions kept bf16, about 282 MiB) and opens its Session;
  `embed` and `tokenize` then take audio parts `{ type: "audio", audio }` beside text and image parts, `audio` mono f32
  samples at 16,000 Hz (`MonoAudio` — `{ data, sampleRate }`, the shape of `decodeWav`'s result —, now exported by the
  subpath). The host computes the audio's log-mel frames itself (upstream's `Gemma4AudioFeatureExtractor` as the
  checkpoint configures it: the samples times the window in f32 as upstream's own product, the FFT and the rest in
  f64, so the frames are within one ulp of upstream's), and the audio is `<|audio>`, one soft token per 40 ms
  (`ceil(L / 4)` of its `L = ceil(samples / 160) − 1` frames — 750 for 30 s) and `<audio|>` in the sequence, counted
  toward the token limits; one tower run per audio, in the order of the parts, image runs included. A
  `ModelInputError` refuses, before the GPU, an audio at another rate (nothing is resampled), one over 480,000
  samples (30 s; upstream's feature extractor truncates it silently, Karume does not truncate), one of at most 160
  samples (no frame), one holding a non-finite sample, and an audio part on a pipeline built without `audio: true`.
  The manifest's `pipelineConfig` gains the optional `audio` (the three audio ids, `hiddenSize`, `maxSoftTokens`,
  `sampleRate`). `vision` and `audio` may be on together; a text call on such a pipeline keeps its vector bit for bit.
- IR: the optional attr `band` (an integer ≥ 0) of `attention` without a states field — key column `n` is visible to
  query row `m` iff `|m − n| ≤ band` — which `@karume/runtime` checks inside the score kernel from positions, so a
  sliding-window band needs no mask tensor. On finite scores it gives the output of the same node fed the band as an
  additive 0 / −inf mask; it is refused on the states form, beside the mask and with `attentionCompute: "a8"`. The exporter (PyPI
  `karume`) gains `karume.band.to_band_form`, with which a recipe declares the band on exported attention nodes in place
  of their mask. The workbench's `kernel-check` entry runs a fourteenth check, `attention-band`.
- `@karume/runtime/tune`: `deriveGeometryProfile` derives a **shared table** with `shared: true` — one table from the
  sweep records of two or more adapters of one vendor and architecture, matched by vendor and architecture without a
  description. The adapters are told apart by their descriptions: every record must carry one (a record without one,
  or records of one description with two device ids, are refused). Each adapter's records are read as a measured
  table's; a geometry is adopted only when, on every adapter, its output is identical and it is at least the
  threshold faster than that adapter's own default in every case of the field, and among those the one with the largest geometric mean of the per-adapter geometric means is taken. No
  timing of one adapter is compared with another's. A shared table carries tile geometries only (no
  `attentionOnline`, no `linearGemv`), and its provenance names every adapter (`provenance.adapters`);
  `geometryProfileMismatch` compares a shared table's vendor and architecture with the adapter's.
  `deriveLinearGemvChoices` and `planGemvMeasurements` refuse a shared table. Without `shared` nothing changes: records
  of two adapters are refused.
- `karume-anima-2.9b` (`anima.SOURCES["anima-2.9b"]`): Anima-2.9B (model `anima-2.9b-preview-v1`, from HF
  `Gazingstars123/Anima-2.9B`), a third party's layer expansion of the Anima base model — its transformer deepened from
  28 to 40 blocks — gets a distribution repository of its own, read by `anima.Pipeline` like the other Anima models.
  Its presets are the Anima ones (`bf16`, `bf16+dit8`, `bf16+dit8-a8`, `bf16+dit8-a8-attn8`, `bf16+dit8-a8-attn8-s16`
  (default) and `bf16-c16`), and its defaults are 28 steps at guidance 4: the default preset downloads
  4.02 GiB, `bf16` 6.61 GiB. Its text encoder, VAE decoder and tokenizers are referenced from `karume-anima`.

### Changed

- `@karume/models/anima`: with guidance, the two DiT runs of a denoise step are queued in one batch and read back
  together, one readback a step in place of two. The images are the same. `onRunDiagnostics` still gets one call per
  run, but the diagnostics of these two carry no `lastRun` / `lastRunTiming`; on a device acquired with
  `gpuTiming: true` the runs go one by one as before and keep them.
- `@karume/runtime`: two embedded tables for Apple `metal-3` adapters. `apple-m5` is the Apple M5's measured table,
  matched by the description `Apple M5` (Chrome reports it with its developer-features flag). `apple-metal-3-shared`
  is a shared table of the M5 and the M2, matched by vendor and architecture: every Apple `metal-3` adapter that
  reports no description (Chrome without the flag) or one no table names runs it in place of the default profile —
  other tile geometries for linear / matmul / bmm at 17 to 64 rows, for conv2d, and for the i8a8 linear up to 512
  rows, the same output bits. `apple-metal-3` still matches `Apple M2` alone. `apple-m5` carries the M5's own GEMV
  choices, derived from two GEMV sweep records of the M5 in Chrome: 43 sequential exceptions of int4 and int8 shapes
  (the same words, ×1.10 to ×1.77 per dispatch at one row), 49 of the default's parallel rows with another row block
  (18 of them with other lanes) and 17 rows added (6 bf16), so with linear at `reorder` a Session on the M5 adds in
  another order on 35 shapes, inside the band. `apple-metal-3-shared` carries none: its adapters run the default
  profile's, as before.
- `@karume/runtime`: the three embedded tables carry GEMV choices derived again from their devices' GEMV sweep
  records under those rules, so on their adapters the GEMV of linear runs other kernels on some shapes — a matter of
  speed there. A sequential variant changes no output bit, so Sessions at `exact` write what they wrote; with linear
  at `reorder` the outputs change inside the band of `linear` on the shapes whose lanes changed or that gained a row
  (the staged form or a row block alone changes no bit). Every Session on an adapter no table matches runs what it
  ran. In `SessionDiagnostics.lastRunPipelines` those dispatches read the keys of the new choices.
  - NVIDIA Ampere (`nvidia-ampere`, from 24 records of an RTX 3080 Ti under Node, Vulkan): 50 sequential variants
    of its own in place of 5, on int4 and int8 shapes of the Gemma 4 QAT models and their MTP drafters, the bf16
    output head of regular E2B and bf16 `10240 × 2560` (×1.10 to ×1.88 per dispatch over the general variant);
    the bf16 output head of regular E4B runs the general variant again. Of the default profile's parallel
    rows, 38 run its own choice — other lanes on 14 (bf16 `512 × 1536` among them, 32 lanes in place of 16), the
    staged form or a row block on the rest —, and 11 shapes take a row the default has none for: int4 and int8
    shapes of the MTP drafters, bf16 `1536 × 2048` of regular E2B and bf16 `2560 × 256` of regular E4B (8 lanes in
    place of 16).
  - NVIDIA Blackwell (`nvidia-blackwell`): bf16 `1536 × 256` reads 8 words ahead in place of 16 at one row and int4
    `2112 × 2816` runs the general variant again; the int8 `262144 × 1536` row takes the staged form in place of a
    row block, and bf16 `2560 × 10240` runs the default profile's row again (16 lanes, plain).
  - Apple M2 (`apple-metal-3`, from 14 records): bf16 `1536 × 2048` and `4096 × 2560` run the default's variant
    again and bf16 `2560 × 2048` reads 8 words ahead in place of 16; int4 `1536 × 6144` and `3840 × 4096` and int8
    `1024 × 256` take a variant of their own, int4 `1536 × 256` and int8 `1536 × 256` another one, and int4
    `6144 × 1536` and `4096 × 1536` run the general variant again; int4 `3840 × 4096`, `1024 × 4096` and
    `1024 × 8192` run other lanes, int8 `1024 × 256` takes a row, and bf16 `1536 × 2048` runs the sequential GEMV
    and the GEMM again.

## [0.23.0] - 2026-11-20

### Added

- Two packages published on JSR from this release, in lockstep with the others: `@karume/safetensors` (a safetensors
  reader that opens a file from its header alone and reads one tensor at a time with ranged reads —
  `openSafetensors`; no dependency) and `@karume/convert` (weights converted while a Session reads them: a tensor
  list encoded against the plan of a distributed preset, served as that preset's container and optionally written
  as one — `openConvertingSource`, `readPlanCodecs`, `writeContainer`, and the name-map reader `parseNameMap` /
  `placeTensors`; `float16Codec`, an option of `openConvertingSource` and `readPlanCodecs`, stores every f16 and
  bf16 initializer of a plan as the given 16-bit codec, the same blocks with a part 0 of its own; depends on
  `@karume/runtime` only). `@karume/models` depends on both.
- `@karume/models/gemma`: a decode step that samples from the top-k reads back the leading logits of the row,
  selected on the GPU, instead of the whole row (16 KiB in place of 1 MiB), and the sampler draws from them. The token
  ids are the ones the whole row gives for the same seed: the sampler ranks, normalizes and draws on the host as
  before, and a step whose selected logits cannot settle the draw (a tie that reaches past them, a NaN, a zero or a
  subnormal among them, a part of the vocabulary that holds too many of them) reads the whole row. It applies to
  samplers with a temperature above 0 and a `topK`, without a repetition penalty or a logit bias — the
  distributions' own sampler among them — on the pipelines that select the maximum on the GPU at temperature 0 (not
  under the expert cache, with a drafter or with `onRunDiagnostics`); it has no option. The stop of a turn that
  samples on such a pipeline carries
  `candidateSelection` (`GenerationCandidateCounts`, a new exported type): the leading logits asked per step (0 = the
  turn did not use the selection), the decode steps drawn from them and the steps that read the whole row. The stop
  of a turn at temperature 0 is unchanged.
- `@karume/runtime/tune`: `runGemvSweep`, the GEMV sweep. On a dedicated device it measures the GEMV choices of
  `linear` at the shapes of its case table — the default profile's GEMV rows and the other integer-storage linears a
  decode token or a draft step of the Gemma 4 distributions runs at one row (the int2 and int4 output heads, the MTP
  drafters) — and the row counts 1, 4, 8, 16 and 64 (the sets `quick`:
  M = 1; `full`: M = 1, 4 and 8; `row-blocks`: M = 16 and 64): per case the
  baseline (what a Session at the level `exact` runs), the sequential variants and row-block heights, whose output
  words must equal the baseline's, and the parallel GEMV at each lane count, plain, staged and — where the device has
  the subgroup features — subgroup, held to the band of `linear` against an f64 oracle on the host. The kernels of a
  case at a row count are measured together: a warm start on the baseline, a quick look at every kernel (only the
  baseline, the default profile's choice at `reorder` and the kernels within `quickLookMargin` of their class's bar
  go on; the others are `screened` rows), the kernels that go on calibrated and checked, then rounds that each time
  every one of them once in a rotating order, so a drift of the device lands on every kernel alike. A case's row
  counts go up from M = 1, and at M = 4 and 8 a reorder candidate that is not a reference is measured only when its
  row in the same run's M = 1 group is timed, held its check and — in a steady group with the default's choice timed —
  is at least ×1.10 faster than that choice; the others are `skipped` rows (their kernel and launch, nothing
  measured), since the derivation reads M = 4 and 8 only for a candidate M = 1 would adopt. The options narrow it by
  case, row count (`rows`; a run without M = 1 skips nothing) and candidate (`candidates`; the references are measured
  either way). It returns a `karume-gemv-sweep/4` record (`GemvSweepReport`): each row carries the fingerprint of its
  kernel and its quick time, each case its own fingerprint, each case and row count the spread of the baseline's
  rounds (`baselineSpread`) and the counts of kernels screened and skipped; it changes no choice. Also
  `gemvSweepCases` (the case table), `gemvSweepCandidateNames` (every candidate name), `QUICK_LOOK_MARGIN` (the
  quick look's default margin of both sweeps), and the types `GemvSweepOptions`, `GemvSweepProgress`,
  `GemvSweepCandidateSet`, `GemvSweepCase`, `GemvSweepCaseEntry`, `GemvSweepCaseSummary`, `GemvSweepChoice`,
  `GemvSweepGates` and `GemvSweepRow`.
- `@karume/runtime`: `GeometryProfile.linearGemv`, an optional field of a geometry profile that holds the GEMV
  choices of `linear` (1 to 64 rows over i2 / i4 / i8 weights): the sequential variant and its per-shape exceptions,
  the thread target of the row-block height, and the shapes that take the parallel GEMV with their lane count and
  their packed and staged flags. These values were constants of the kernel; they are now the default profile's, and
  a table without the field runs with them (the choices that changed are listed under Changed).
  `acquireGpu({ geometryProfile })` and `parseGeometryProfileJson` of `@karume/runtime/tune` accept the field, and
  `deriveGeometryProfile` with a `base` carries the base's `linearGemv` as it is.
  `SessionOptions.linearGemvRowsThreadTarget` still replaces the thread target when given.
- `@karume/runtime/tune`: `deriveLinearGemvChoices`, which derives a table's `linearGemv` from GEMV sweep records of
  its adapter, read group by group (a record's case at one row count): a group is evidence where its rows and its case
  carry the current runtime's fingerprints, the default profile's choices it names are the current ones and its
  baseline's rounds spread at most ×1.25, so a change to one kernel or one case leaves the other groups standing and
  records that each hold part of the cases add up. A candidate replaces the default profile's choice for a shape only
  when groups of at least two records are evidence for it, it is at least ×1.10 faster than that choice in every one,
  and its check held in every current group. The identical class writes the sequential variant's per-shape exceptions
  (no Session's numbers change), the reorder class the parallel rows' lanes and staged flag (Sessions at `reorder`
  change their numbers inside the band; only with that evidence at every row count a parallel row serves); the thread
  target, the general variant and the rows with packed activations stay. It returns the field (absent when nothing is
  adopted), one decision per shape with the gains per group or why it was kept, the groups that are not current, the
  lines that state them and the records used with how much of each is current, and refuses another format, adapter,
  wall-clock or quantized timing, the same record twice and no record. `planGemvMeasurements` reads the same records
  and lists, per case and row count, the candidates the derivation reads that fewer than two records hold a current
  group of (a screened or skipped row counts as looked at). Also the types `DeriveLinearGemvOptions`,
  `GemvMeasurementPlanning`, `GemvMissingMeasurement`, `GemvSweepInput`, `LinearGemvDecision`, `LinearGemvDerivation`,
  `LinearGemvGain`, `LinearGemvRecordGroups`, `LinearGemvStaleGroup` and `PlanGemvMeasurementsOptions`. The generator
  of the embedded tables (`tools/geometry-profiles`) takes such records as `--gemv-records`, alone for a registered
  table, and with `--gemv-plan` writes the workbench batch that measures, twice, what they lack; no embedded table
  changes.
- `@karume/runtime`: the parallel GEMV takes float-stored weights. A row of a geometry profile's
  `linearGemv.parallelShapes` may name a `bf16`, `f16` or `f32` shape (no group, no packed activations; plain or
  staged). A Session with linear at `"reorder"` then runs the parallel GEMV for 1 to 8 rows of that shape, inside the
  band of `linear`; at `"exact"` it keeps the sequential GEMV at one row and the GEMM above, bit for bit. A
  float-stored linear is never paired with packed activations or fused with a following `static_quantize`, and has
  no subgroup form. The default profile names 17 bf16 linears of regular Gemma 4 E2B and E4B (`2048 × 1536`,
  `256 × 1536`, `6144 × 1536`, `1536 × 6144`, `1536 × 256`, `4096 × 1536`, `512 × 1536`, `1536 × 4096`,
  `1536 × 12288`; `2048 × 2560`, `512 × 2560`, `256 × 2560`, `2560 × 2048`, `2560 × 10240`, `4096 × 2560`,
  `1024 × 2560`, `2560 × 4096`): a Session at linear `"reorder"` on such weights runs the parallel GEMV for 1 to 8
  rows of those shapes on every adapter, in place of the sequential GEMV at one row and the GEMM above. They are
  the shapes on which an RTX 3080 Ti (Node, Vulkan), an RTX 5070 Ti (Chrome, D3D12) and an Apple M2 (Chrome,
  Metal) all measured it at least ×1.09 faster at 1, 4 and 8 rows. Regular Gemma 4's `bf16-fast` (below) declares
  linear at `"reorder"` on bf16 weights, so its Sessions run these rows.
- `@karume/runtime/tune`: the GEMV sweep measures float-stored shapes. Its case table gains the 25 linears of
  regular Gemma 4 E2B and E4B in bf16, at 1, 4 and 8 rows; past one row their baseline is the GEMM (candidate
  `gemm`), which is what an `exact` Session runs there, and `deriveLinearGemvChoices` reads a parallel row of such a
  shape against it. `GemvSweepChoice` is a union of two exported types: `GemvSweepFamilyChoice`, a member of the GEMV
  family, and `GemvSweepGemmChoice`, `{ id: "gemm-f32", storage, v4 }`, for that baseline. That GEMM is built with the
  tile geometry of the profile the sweep's device resolves to — what a Session there runs —, the record names the
  profile (`geometryProfile`), and the derivation reads such a group as current only when its GEMM is the kernel the
  table it derives for builds.
- `@karume/runtime/tune`: the GEMV sweep measures the row-blocked parallel GEMV at 4 and 8 rows (candidates
  `staged-l<lanes>r<rows>`; a row's `choice` carries `parallelRows`), for the lane counts M = 1 leaves adoptable and
  the default row's, and measures the default row's own kernel of M = 1 there as well. `deriveLinearGemvChoices`
  derives the row block of a parallel row with its lanes, by one rule against a reference row — the default's row
  where M = 1 keeps it, an adopted candidate without a row block: a row block (or none) replaces the reference's
  only when, at the row counts where the two run different kernels, it is slower in no group and at least ×1.10
  faster in every group of one row count or more. A candidate is held against the default's choice at 4 and 8 rows
  with the row block the derivation gives it, so one that is slower there with its own kernel is adopted when its
  row-blocked form is not. `LinearGemvDecision` carries `defaultRowBlock`, `derivedRowBlock` and `rowGains` (the
  type `LinearGemvRowGain`).
- `@karume/runtime`: the subpath `@karume/runtime/container`, for a package that produces container bytes: the
  canonical serializer of the model descriptor (`serializeModelDescriptor`), the format's sha256 (`sha256Hex`,
  `asSha256Hex`), the f16 and bf16 decoders (`decodeF16`, `decodeBf16`) and the types of the model descriptor and
  of an initializer's supply plan. Reading a container stays `openContainer`. A `BlockSource` that produces its
  bytes itself declares `verified: true`.
- `@karume/models/anima`: `Pipeline.fromSingleFile(file, ref, options)` builds a pipeline from a single Anima weights
  file — the upstream release or a fine-tune, as a `Blob` / `File` or a ranged reader `{ size, read(offset, length) }`
  (the type `SingleFileSource`) — and a distribution, with no export step. The file must be safetensors; its tensors
  are placed with the distribution's name map and converted while each Session reads them. A preset decides what is
  quantized, and what it does not quantize keeps the precision of the file: the transformer is converted against an
  int8 quant's plan from any float dtype, and under a quant that stores it as a float (`bf16`, `bf16-c16`) against the
  plan of that quant's `bf16` container with its 16-bit weights stored as the file's dtype (BF16 as bf16, F16 as f16:
  the file's own bits, never rounded) with the quant's options — a BF16 transformer under f16 linear compute
  (`bf16-c16`, or an explicit `linearCompute: "f16"`) runs as the distributed preset does; the text conditioner, when
  the file holds one, against the model's `bf16` text conditioner the same way, whatever the quant; no f16 container
  is read. The text encoder and the VAE decoder come from the distribution, and a component named in `components`
  from its replacement. The converted parts are neither downloaded nor counted in the progress, and everything that
  needs no tensor byte is refused before a weight part is downloaded — among it a component stored as a float whose
  tensors mix dtypes or are F32. The pipeline reads the file for as long as it lives. Every Session build of a
  component from the file converts it again (in the default per-stage residency, every generate); the option
  `retainConverted: true` (`FromSingleFileOptions`, which `fromPretrained` does not take) keeps the converted weights
  in host memory so that only the first build reads the file, at their converted size (Anima's transformer: about
  1.8 GiB as int8, 3.6 GiB as bf16) until the pipeline is released.
- `karume-gemma4` (regular Gemma 4 E2B / E4B): the preset `bf16-fast`, the same weights as `bf16` (E2B's int8 drafter
  included), declaring `numerics: { level: "reorder" }` — the declaration of the q4_0 QAT line's `i4-fast`. The linears
  whose bf16 shape has a parallel row in the geometry profile run the parallel GEMV (on the default profile 207 of
  E2B's 277 and 216 of E4B's 344, on an RTX 3080 Ti 207 and 258; the output heads and the other shapes keep the
  sequential GEMV), and the states-form
  attention runs its parallel reductions with the row statistics folded into PV. Its tokens can differ from those of
  `bf16`, which stays the default and keeps the reference summation order. A decode token took ×0.51 to ×0.78 of
  `bf16`'s time on an RTX 3080 Ti and an RTX 5070 Ti and ×0.93 to ×0.95 on an Apple M2 (E2B and E4B, without E2B's
  drafter; with it, not measured). `karume-gemma4` carries it from this release.

### Changed

- `@karume/runtime`: the sequential GEMV of one row runs another variant of its kernel on more shapes. A variant
  changes which columns a workgroup takes and how many weight words it reads before it multiply-adds them, not the
  order of the additions: outputs do not change by a bit, so a Session at `exact` runs it.
  - On every adapter, 22 bf16 linears of regular Gemma 4 E2B and E4B read 8 or 16 words ahead where they read 4
    (the rows of the default geometry profile, `GeometryProfile.linearGemv.sequential.shapes`), unless the adapter's
    table names another variant for one of them (below). They are the rows two measured devices are both faster
    with: ×1.17 to ×1.89 per dispatch on an RTX 3080 Ti (Node, Vulkan) and ×1.015 to ×1.495 on an RTX 5070 Ti
    (Chrome, D3D12), the words compared on both.
  - On every adapter an int8 `262144 × 1536` linear runs the general variant in place of 16 columns per workgroup,
    so its dispatch reads `linear_gemv:v1:f32:c32u4:wi8` in `SessionDiagnostics.lastRunPipelines` in place of
    `…:c16u4:wi8`; no shipped model has a linear of that shape stored as int8.
  - On NVIDIA Ampere adapters, five more shapes: the embedded table `nvidia-ampere` now carries GEMV choices of its
    own (`linearGemv`) — the default profile's with 16 columns per workgroup on the int4 output heads of the Gemma 4
    q4_0 QAT E2B and E4B models (`262144 × 1536`, `262144 × 2560`), 8 words ahead on bf16 `10240 × 2560`, 16 on
    the MTP drafter shape int4 `256 × 2048`, and 16 columns per workgroup on bf16 `262144 × 2560`, the output head
    of regular E4B. An RTX 3080 Ti gains from them (×1.18 to ×1.87 per dispatch on the first four, ×1.62 to ×2.14 on
    the last); an RTX 5070 Ti is slower with the first four (×0.89 to ×0.95), so they are not rows of the default,
    and neither its records nor an Apple M2's adopt the fifth.
  - On NVIDIA Blackwell adapters, 42 more shapes of int4 (33) and int8 (9) storage read 8 or 16 words ahead: rows
    of the embedded table `nvidia-blackwell`, derived from GEMV sweep records of an RTX 5070 Ti in Chrome (D3D12),
    each at least ×1.10 faster per dispatch than `c32u4` in every record, the words compared in each. Of the 22 bf16
    rows, two read 16 words ahead with 16 columns per workgroup there, `1536 × 256` and `4096 × 2560` (×1.20 to
    ×1.21 and ×1.12 to ×1.13 faster than the default's variant); the other 20 are the default's.
  - On an Apple M2 (the adapter `apple` / `metal-3` / `Apple M2`), the embedded table `apple-metal-3` now carries
    GEMV choices of its own, derived from GEMV sweep records of an M2 in Chrome (Metal): 17 of the 22 bf16 rows run
    another variant of 32 to 256 columns per workgroup (×1.10 to ×1.54 faster per dispatch than the default's), and
    64 more shapes of int4 (55) and int8 (9) storage of the Gemma 4 lines run 128 or 256 columns per workgroup
    (`c128u4`, `c256u4`, `c128u8`; ×1.11 to ×2.56 over `c32u4`). The records compare every variant's words with
    the baseline's on Metal, and the table holds only variants whose words were equal in every record, so a Session
    at `exact` on an M2 runs them. An Apple adapter that reports no description (Chrome on an M5) matches no table
    and runs the default's rows.
  - In `SessionDiagnostics.lastRunPipelines` those dispatches read `linear_gemv:v1:f32:c16u8:wbf16`,
    `…:c16u16:wbf16` or `…:c32u16:wbf16`, on Ampere also `…:c16u2:wi4g32`, `…:c16u16:wi4g32` and
    `…:c16u4:wbf16`, and on an M2 keys of 32 to 256 columns such as `…:c128u4:wi4g32` or `…:c256u8:wbf16`, in place
    of `…:c32u4:…`.
  - On an RTX 3080 Ti under Node a decode token of regular Gemma 4 `bf16` takes 18.8 ms in place of 23.4 ms (E2B)
    and 27.7 ms in place of 36.1 ms (E4B). Of the QAT line, E4B `i4` takes 23.6 in place of 24.4 ms and E4B
    `i4-fast` 11.1 in place of 11.9 ms; E2B `i4-fast` read 6.4 in place of 6.7 ms once and 6.49 in place of 6.53 ms
    when repeated, and E2B `i4` shows no difference the measurement resolves. On an RTX 5070 Ti in Chrome a decode
    token of regular E2B `bf16` takes 19.1 ms in place of 22.9 ms.
- `@karume/runtime`: on the adapters of the three embedded tables the parallel GEMV of linear at the level
  `reorder` runs the choices derived from that device's own GEMV sweep records in place of the default profile's,
  which an RTX 3080 Ti measured (every embedded table now carries `linearGemv`):
  - NVIDIA Blackwell (`nvidia-blackwell`, an RTX 5070 Ti in Chrome, D3D12): other lanes on 24 of the default's
    rows, the staged form on 32, another row block on 7, and a row on 20 shapes the default profile has none for —
    int4 and int8 shapes of the MTP drafters, the int2 output heads of the mobile QAT line and 5 bf16 linears of
    regular Gemma 4 E2B and E4B. Of the default's 17 bf16 rows, `2560 × 10240` and `2560 × 4096` take 32 lanes,
    staged, in place of 16.
  - Apple M2 (`apple-metal-3`, Chrome, Metal): other lanes on 34 of the default's rows (4 of them bf16, at half
    the lanes), the plain form in place of the staged one on 15, another row block on 42, and a row on 13 shapes the
    default profile has none for — int4 and int8 shapes of the MTP drafters and 3 bf16 linears of regular E2B and
    E4B (`8960 × 1536`, `1536 × 2048`, `2560 × 256`).
  - NVIDIA Ampere (`nvidia-ampere`, an RTX 3080 Ti under Node, Vulkan): a row on bf16 `2560 × 256` of regular E4B
    (16 lanes); every other row is the default's.

  Each row of a table's own met the derivation's ×1.10 over the default's choice in every record that is evidence.
  Of regular Gemma 4's presets only `bf16-fast` (above) declares linear at `reorder`, so only
  its Sessions run the bf16 rows. On an RTX 5070 Ti in Chrome, with the choices of `nvidia-blackwell` before its
  derivation from 82 records, a decode token of QAT 12B `i4-fast` takes 15.3 ms in place of 18.9 ms with the
  default's choices (E2B and E4B by 1 to 3 %, which the measurement does not resolve). With the tables as they are
  now only E2B is measured end to end, the table's choices against the default's: on the RTX 5070 Ti 10.03 against
  11.57 ms a token with `bf16-fast` and 5.74 against 5.76 ms with the QAT `i4-fast`, on an Apple M2 60.41 against
  60.47 and 24.88 against 27.34 ms; `nvidia-ampere`'s table is not measured end to end. On such an adapter the
  outputs of a `reorder` Session change inside the band of `linear` where the lanes changed or a row was added.
  Sessions at `exact` there, and every Session on an adapter no table matches, write what they wrote. The memory
  estimate plans with the default profile's choices as before; for the Gemma 4 distributions it gives the same
  numbers ([limitations](docs/limitations.md)).
- `@karume/runtime`: with linear at the level `reorder`, five linear shapes of the Gemma 4 MTP drafters take the
  parallel GEMV in place of the sequential one: int4 (group 32) `256 × 3072` and `256 × 1024` of the q4_0 QAT E2B / E4B
  drafters, and `1024 × 7680`, `1024 × 4096` and `1024 × 8192` of the 12B drafter. A drafter run of the `i4-fast`
  presets of `karume-gemma4-qat` is faster (on an RTX 3080 Ti its GPU time falls by 28 % on 12B and 8 % on E2B). The
  drafts can differ inside the band of `linear`; the decoded tokens are those of plain decode either way. Sessions at
  `exact` do not change. A row applies to every linear of its shape: `1024 × 4096` is also the shape of the int4
  FFN-down linears of the SBV2 text encoder, which take it only in a Session created directly with linear at
  `reorder` and at most 8 rows (the sbv2 pipeline does not accept `numerics`).
- `@karume/models`: a generation given a `signal` no longer waits for a timer before every decode run. The abort check
  at a decode step's boundary needs the event loop to have turned since the check before it, and a decode step already
  hands the thread back while the GPU works on its run: the loop now arms its `setTimeout(0)` at one boundary and, at
  the next, checks at once when that timer was delivered meanwhile; it waits for a timer as before only when it was
  not (a run that settled without the event loop turning, or inside the timer's delay) and at the first decode step.
  Under Node, where a `setTimeout(0)` is a 1 ms timer, a short decode token was paying it in full. What an abort does is
  unchanged except in one case: an abort whose task is still queued at the moment a decode run returns is seen after the
  next run, so one more token is delivered. Prefill chunks, the other pipelines' stage boundaries and generations
  without a `signal` are as before. Applies to every generation surface of the Gemma 4 pipelines (`chat`,
  `ChatSession`, `sequence`), with or without a drafter, the decode run-ahead or the expert cache.
- `@karume/runtime`: a linear at the level `reorder` with 2 to 8 rows — the verify run of speculative decoding, a
  short prefill — runs a row-blocked form of the parallel GEMV on the shapes whose profile row carries a row block
  (`rowBlock` of a row of `GeometryProfile.linearGemv.parallelShapes`: 2, 4 or 8). A thread holds one lane of one
  output column for several rows, so the weights are read and decoded once instead of once per row, and the
  activations are staged per row in workgroup memory. Outputs are bit-identical to the parallel GEMV at the same
  lanes (a verify row still equals the decode row of the same input); the pipeline key of such a dispatch is the
  staged key with `:r<rows>`, and M = 1, the level `exact`, the subgroup form and packed-activation rows are
  unchanged. A table refuses a row block the kernel does not exist at (its staged activations must fit 16,384 B of
  workgroup storage), one on a packed-activation row, and one on a float-stored row (bf16, f16, f32: the row-blocked
  kernel exists for i2, i4 and i8 storage, and a float-stored parallel row runs its kernel of one row at 2 to 8
  rows). 25 rows of the default profile — Gemma 4 q4_0 QAT shapes of E2B, E4B, 12B and 26B — carry the row block the
  RTX 3080 Ti measured faster at 4 and at 8 rows in two sweeps (×1.1 to ×3.4 per dispatch); `nvidia-ampere` runs
  them as they are, and `nvidia-blackwell` and `apple-metal-3` carry row blocks of their own (above). On the
  RTX 3080 Ti under Node the verify run of a q4_0 QAT E2B `i4-fast` speculative decode takes 10.0 ms instead of
  13.8 ms (1.36 instead of 1.93 times a decode step), and a 128-token speculative turn 0.96 s instead of 1.20 s
  (1.02 to 1.05 s without speculation).
- The workbench's `gemma4-bench` entry has two switches that change the geometry profile an arm's devices are
  acquired with: `default-gemv` (the adapter's table without GEMV choices of its own, so the default profile's) and
  `general-sequential` (no per-shape exception of the sequential GEMV). One interleaved run then compares what a
  table's GEMV choices buy on the host's GPU, in a browser as under Node. With either switch on any arm, every visit of
  every arm takes a device of its own, and the record states per arm the choices it ran with
  (`data.arms[].gemvChoices`); a bench without them runs on one device as before.
- The workbench's `kernel-check` entry runs a thirteenth check, `gemv-parallel-rows`: the row-blocked parallel GEMV
  against the parallel GEMV at the same lanes, word for word, at every lane count and row block the kernel exists at.
- `@karume/runtime`: `expert_linear` in a run of 2 to 768 tokens walks an expert's weight row once for the rows
  that picked it (up to 8 rows to a walk) where the weight row has 64 words or more — of Gemma 4 26B A4B's two
  projections, gate_up. Outputs do not change by a bit; in `SessionDiagnostics.lastRunPipelines` the key of such a
  dispatch gains `:rows8` (the name of the form). Under the expert cache with self-speculation at depth 4 a 26B
  decode token took ×0.85 of the time on an RTX 3080 Ti that was throttling (the verify of 5 rows is such a run),
  and the prefill's chunks of 8 rows ×0.68 to ×0.90; a run of one token is unchanged.
- Error messages and diagnostics of `@karume/runtime`, `@karume/hub` and `@karume/models` no longer cite a decision
  record by number; each states the cause and, where the caller can act, what to do. Code that matched on such a
  citation in a message needs another substring.
- `@karume/runtime/tune`: `runGeometrySweep` starts every case with a warm start on its default geometry (passes
  under load until three in a row agree within 2 %, at least 1 s and at most 5 s of load or 125 passes), so the
  case's first calibration no longer reads a device still on its idle clocks. In `runGeometrySweep` and in the
  single-dispatch timings of `runAttentionRouteBench`, a calibration whose pass comes out below a quarter of the
  80 ms target is done again after a warm start, up to three calibrations in all. The warm start adds no field to
  either record; a sweep takes a few seconds longer per case.
- `@karume/runtime/tune`: the candidate sets `"quick+"` (the default) and `"full"` of `runGeometrySweep` measure the
  skeleton forms of the f32 GEMM and conv2d's counter decode (`GemmGeometry.form` / `decode`, perf-ledger K-88) on
  every tile: a linear / matmul / bmm case each tile and the tile with each form, a conv2d case each tile, with each
  form, with the decode, and with the decode and each form (the names a record's rows carry: `…:tb-un`,
  `…:tas-tb-un`, `…:dec`). The fused attention and `"quick"` measure the tiles alone. `deriveGeometryProfile` reads
  such a row as a geometry of its own under its one adoption rule and writes an adopted one into the table's
  `gemmRows` rule or `conv2d` field with its fields; it refuses a row that carries a field its op does not take. A
  sweep of every case has 1,517 rows at `"quick+"` (821 before) and 10,040 at `"full"` (6,269 before). The case
  sets, the default kernels and their fingerprints do not change: a stored table still matches.
- `@karume/runtime`: the embedded table `nvidia-blackwell` (NVIDIA Blackwell adapters, measured on an RTX 5070 Ti in
  Chrome on D3D12) is derived again from one `quick+` sweep and adopts the skeleton forms and the counter decode: its
  `gemmRows` rules above 64 rows carry a form (×1.07–1.11 over the default geometry on the sweep's linear / matmul /
  bmm cases) and both `conv2d` fields a form with the decode (×1.20 and ×1.26); the tiles of two rules of 129 to 512
  rows, of `conv2d.rows64`, of the i8a8 linear above 512 rows and of the i8a8 attention's ①QK move with it. Speed
  only: every timed row of the sweep is identical to the default geometry's output, and the pipeline keys of those
  kernels now end in `:tb-un`, `:tas-tb-un` and, for conv2d, `:dec`. The other embedded tables' geometries are
  unchanged.
- Exporter: `karume.quantize.round_weights_to_f16` follows the rule `round_weights_to_bf16` follows — it rounds only
  what the checkpoint carries (every parameter and the persistent buffers) and leaves non-persistent buffers computed
  at init, such as RoPE's `inv_freq`, at their f32 values. Before, it rounded every f32 buffer, so the constants an f16
  export folds from such a buffer (the RoPE tables of Anima's text encoder and text conditioner, and of the ModernBERT
  text backbone of the small Irodori models) came from a rounded seed, and a component exported with f16 storage was
  a different graph from the same component exported with bf16 storage. From the next export on, those constants are
  computed from the f32 seed; distributed files are unchanged until they are exported again.

### Breaking

- `@karume/runtime`: a Session's numerics are declared as a requirement level instead of by options that name a
  kernel. `SessionOptions.numerics` is `{ level?, ops? }`: `level` is `"exact"` (the reference kernel's bits on this
  device — the default) or `"reorder"` (another summation order, inside the op's band) for the whole model, and `ops`
  overrides it per op kind (`linear`, `attention`, `rms_norm`). The options `linearGemvReduce`, `stateAttentionReduce`,
  `rmsNormReduce` and `linearGemvPlanes` are removed, from `SessionOptions` and from the memory estimate's options:
  - `linearGemvReduce: "parallel"` is `numerics: { ops: { linear: "reorder" } }`;
  - `stateAttentionReduce: "parallel"` and `"parallel-fused"` are `numerics: { ops: { attention: "reorder" } }`, which
    folds the row statistics into PV wherever the shape admits it (the fold is checked to give the bits of the
    unfolded form);
  - both together are `numerics: { level: "reorder" }`;
  - the subgroup forms (`linearGemvReduce: "parallel-subgroup32"`, `rmsNormReduce: "subgroup32"`) and the byte-plane
    GEMV (`linearGemvPlanes`) are no longer selectable through the public surface: no adapter is measured to gain from
    them end to end, and a level does not select a kernel that was not.
  `packedStaticQuantize` now requires linear at `"reorder"` (it required `linearGemvReduce: "parallel"`). `"reorder"`
  together with `linearCompute: "a8"` or `"f16"` is accepted and leaves linear on that approximation's kernels. The
  types `LinearGemvReduce`, `StateAttentionReduce` and `RmsNormReduce` are no longer exported; `NumericLevel`,
  `NumericOpKind` and `Numerics` (the type of `SessionOptions.numerics`) are. The memory estimate takes the same
  declaration as `EstimateOptions.numerics` (omitted, it estimates the reference kernels).
- `@karume/runtime`: the three fusions that keep the unfused plan's bits — rms_norm→add, linear→static_quantize (on the
  parallel GEMV) and gelu_tanh→mul→static_quantize — always apply, and their options `fuseRmsNormAdd`,
  `fuseLinearStaticQuantize` and `fuseGeluMulStaticQuantize` are removed, from `SessionOptions` and from the memory
  estimate's options: a caller drops them. Outputs do not change; the fusion counts of
  `SessionDiagnostics.lastRunFusions` and the pipeline keys of Sessions that did not set the options do.
- `@karume/hub`: the manifest's `session` vocabulary follows: `numerics` is added (`SessionSpec.numerics`, with the
  exported types `NumericsSpec` and `NumericLevel`), and `linearGemvReduce`, `stateAttentionReduce`, `fuseRmsNormAdd`,
  `fuseLinearStaticQuantize`, `fuseGeluMulStaticQuantize` and `linearGemvPlanes` are removed. A manifest that
  declares a removed key is rejected.
- `@karume/models` (Gemma 4): the pipeline options `linearGemvReduce`, `stateAttentionReduce`, `fuseRmsNormAdd`,
  `fuseLinearStaticQuantize`, `fuseGeluMulStaticQuantize`, `linearGemvPlanes` and `rmsNormReduce` are removed, and
  `numerics` is added, on `gemma.PipelineOptions` and on the mobile QAT pipeline's options, which share them; the
  removed values map to `numerics` as in the `@karume/runtime` entry above. An explicit `numerics` composes with the
  selected preset's per field: an explicit `{ ops: { attention: "exact" } }` keeps the levels the preset declares for
  the other op kinds.
- `karume-gemma4-qat` (Gemma 4 E2B / E4B / 12B / 26B): the `i4-gemvpar` preset is removed, because it declares the same
  numeric requirement as `i4-fast` over the same weights. A caller that selected `i4-gemvpar` selects `i4-fast`.
  `karume-gemma4-qat-mobile` keeps its `i4-gemvpar`.
- `@karume/hub`: the distribution manifest is `karume/6` and the hub reads only `karume/6`. A `karume/5` manifest is
  refused as an unsupported format, with a message that names the exporter's upgrade command. `karume/6` is `karume/5`
  plus one optional top-level member, `nameMap` (`Manifest.nameMap`): the reference (`path`, `size`, `sha256`) of the
  repository's name map, a `karume-name-map/1` file that says which tensor of an upstream weights file is which
  initializer of which component. It is checked like every file reference and names a file of the repository itself;
  no selection of the hub includes it (`anima.Pipeline.fromSingleFile` fetches it). Every distribution repository's
  manifest is published again as `karume/6` (with its card). Most repositories keep their weights; `karume-anima` /
  `karume-anima-extra` gain `name-map.json` and move to bf16 (below), and the three Gemma 4 repositories declare
  `numerics` in place of the removed session keys (`karume-gemma4` gains `bf16-fast`, `karume-gemma4-qat` loses
  `i4-gemvpar`). Every `SOURCES` entry of `@karume/models` moves to the new main of its repository. Published
  versions pin their repositories' revisions and keep working.
- Exporter: `karume dist` writes `karume/6`. A recipe declares its family's name map (`Pipeline.name_map`); the assembly
  checks its format tag, copies it to `name-map.json` at the repository root and references it. `karume upgrade
  <repository directory> [--name-map <file>]` rewrites a `karume/5` repository's manifest in place (the same content,
  the new format, the card's statement of the format; no weights file is touched).
  The upgrade does not rewrite a preset's `session`: a `karume/5` repository whose presets declare one of the removed
  session keys (above) is built again from its recipe, or its declarations rewritten to `numerics`, before the hub
  reads it. The exporter is not published on PyPI yet; the command runs from a checkout of the repository.
- `@karume/runtime/tune`: `runGeometrySweep` starts every case with a quick look: after the case's warm start every
  geometry gets one short timed pass, and only the default geometry and the candidates whose quick time is at most
  `GeometrySweepOptions.quickLookMargin` (×1.25, `QUICK_LOOK_MARGIN`) times the default's are timed in full; the others
  are rows marked `screened` with their quick time (`quickPerDispatch`) and no rounds, digest or comparison. A margin
  of 0 times every geometry. The record is `karume-geometry-sweep/4` (`settings.quickLookMargin`, the rows'
  `quickPerDispatch` and `screened`, each case's `screened` count), and `deriveGeometryProfile` reads `/4` only: a
  `/3` record is refused, naming its format, and a screened row is no observation (a geometry screened out in a case no
  record timed it in is not adopted for that case's class). A saved `/3` record no longer derives a table: a family
  regenerates from a new sweep. Of the embedded tables, `nvidia-blackwell`'s geometries are derived from a `/4`
  record (under Changed); those of `nvidia-ampere` and `apple-metal-3` stay as they are.
- `karume-anima` / `karume-anima-extra` (Anima, all seven models): every float-stored component is bf16, the upstream
  checkpoints' own values, and the presets are named from that base. `f16+dit8` → `bf16+dit8`,
  `f16+dit8-a8` → `bf16+dit8-a8`, `f16+dit8-a8-attn8` → `bf16+dit8-a8-attn8`, `f16+dit8-a8-attn8-s16` →
  `bf16+dit8-a8-attn8-s16` (the default), `f16-c16` → `bf16-c16` (the original weights, the transformer computed in
  f16); `bf16` is unchanged, and `f16` is removed — with a bf16 transformer it is `bf16`. There is no alias: against a
  revision with the new manifest, an old name is refused as an unknown preset, with the available names listed (`bf16`
  replaces `f16`). A caller that omits `quant` gets `bf16+dit8-a8-attn8-s16`, whose text encoder, text conditioner and
  VAE decoder are now bf16, so its images differ from the earlier default's. The f16 files leave both repositories;
  the revisions published versions pin keep them and keep working.
- `karume-irodori-v4-small`: the f16 container of the text backbone (`v4-small/backbone/model.f16-*`, which
  `karume-irodori-v4.1-small` and `karume-irodori-v4.1-small-mf` reference) is exported again under the exporter's f16
  rule above, so its four RoPE tables are computed from the f32 seed — the values the f32 and i8 containers already
  carry; no other tensor and no other container changes. The `f16` preset of v4-Small, v4.1-Small and v4.1-Small-MF
  therefore gives slightly different outputs. The backbone's output moves by at most 1.3e-2 (62 to 92 dB of signal to
  difference over six text and caption cases, the long caption moving most) and lies closer to the f32 backbone's (on
  the long caption, 61 → 68 dB). On the CPU reference of the full loop the latent moves by at most 1.4e-2 for v4-Small
  (40 steps, relative RMS 4.3e-4, |z| up to 5.1) and 2.4e-2 for v4.1-Small-MF (4 steps, relative RMS 2.4e-3). The
  other presets are unchanged, and so is `karume-irodori-v4-large`, whose f16 backbone already kept those constants at
  f32. Published versions pin the previous revision and keep it.

## [0.22.0] - 2026-11-14

### Added

- `@karume/models` (Irodori): the pipeline reads a distribution whose tokenizer asset is in the shared Gemma format
  (`karume-gemma-tokenizer/1`), for upstream's Irodori-TTS v4-Large, whose text tokenizer is T5Gemma 2's Gemma BPE
  tokenizer (ADR 0151). The asset's `format` key picks the tokenizer: absent is the Unigram asset of the v4 / v4.1
  Small models, `karume-gemma-tokenizer/1` the Gemma one, and any other value fails. Such an asset has no rare-token
  split table, so `splitRareTokens` omitted is off and `true` is a `ModelInputError`. The Gemma tokenizer reader
  accepts the post_processor that prepends `<bos>` alone (`spec.postProcessor: "bos"`). The distribution, under the
  Gemma Terms of Use, is published as `hdae/karume-irodori-v4-large` and pinned as `irodori.SOURCES["irodori-v4-large"]`
  (also in `KARUME_SOURCES`); its default preset is `i8-a8`, and its presets are `f16` / `i8` / `i8-a8` / `i8+dit4`
  (no `f32`). It references its codec pair at `karume-irodori-v4-small`; the tokenizer asset is its own.

## [0.21.0] - 2026-11-14

### Added

- `@karume/runtime`: `SessionOptions.fusionRules`, fusion rules written outside the runtime with `defineRule` of
  `@karume/runtime/kernel`. A rule folds a run of the graph's built-in ops into its own kernel dispatches; the graph
  and the container are unchanged. The rules are fixed at construction and tried before the built-in rules, in the
  order given; a hit counts under the rule's `<namespace>/<rule>` name in `lastRunFusions`. Construction refuses
  anything that `defineRule` did not build, a built-in rule and a name given twice. The memory estimate plans with
  the rules when given them (`EstimateOptions.fusionRules`) and counts their steps after fusion (ADR 0148).
- `@karume/runtime`: `EstimateOptions` takes the remaining Session options the fusion pass reads, with their types
  taken from `SessionOptions`, so one options object can be given to a Session and to its estimate:
  `fuseRmsNormAdd`, `fuseLinearStaticQuantize`, `fuseGeluMulStaticQuantize`, `packedStaticQuantize`, `integerGemv`,
  `linearGemvPlanes`, `linearGemvReduce`, `rmsNormReduce` and `fusionRules`, plus the device limit
  `maxComputeWorkgroupsPerDimension`. The estimate plans fusion with them through the same mapping and checks as
  Session construction, and counts the windows these fusions take after fusion. A non-empty `fusionRules` needs
  both `maxStorageBufferBindingSize` and `maxComputeWorkgroupsPerDimension`.
- `@karume/runtime/kernel`, an experimental entry for writing those rules (it may change in a minor version while
  the package is 0.x): `defineRule` (a name `<namespace>/<rule>`, a declared contract class, dispatch keys under
  `ext:<namespace>:`, a matcher that reads the nodes, the graph's use counts and outputs and the device's limits —
  `FusionMatchContext`, `FusionLimits`), the predicates `allF32` / `sameShape`, the WGSL parts that keep the unfused rounding
  (`prologueUnaryWgsl`, `fusedBinaryWgsl`, `SIGMOID_STABLE_WGSL`, `TANH_STABLE_WGSL` with `IS_NAN_BITS_WGSL`, and the
  rounding barrier `stagedLoopWgsl` / `stagedF32`), `CodegenError` and the types a rule names (ADR 0148).
- `@karume/runtime/kernel`: `elementwiseValueWgsl` (with its op type `ElementwiseValueOp`), the value text the plain
  elementwise kernels compile for every unary and binary op that maps f32 to f32 (`neg` to `gelu_tanh`, `clamp`,
  `clamp_min` and `leaky_relu` with their scalar attrs, `add`, `sub`, `mul`, `div`) and the helper functions it calls,
  so a rule over any of them keeps the unfused rounding without copying text. The plain kernels' WGSL is unchanged.
- `@karume/runtime/tune`: `runSessionAb`, a wall-clock A/B of whole runs for accepting or dropping a fusion rule on
  measured end-to-end time and u32 identity of the outputs. Two or more arms (`sessionArm` builds one from a prepared
  model, the GpuContext, Session options and feeds; a pipeline passes its own `open` / `run` / `close` value, with an
  optional `report` of its counts) run an untimed warm-up round, then forward and reverse in every round (A B B A); the
  clock spans each run alone, and the counts are read after it stopped. Every run must report the counts of its arm's
  first run, and every run's outputs are compared with a copy of the first arm's first outputs. The record
  (`karume-session-ab/1`, plain JSON) keeps the environment the caller states, every raw time, the fusion and dispatch
  counts each arm reported and each arm's worst run against the first arm's outputs. `sessionAbStatistics` and
  `judgeSessionAb` are pure functions of a record: the median of the paired round differences, the gain, the noise
  floor (how far an arm moves against itself within a round), the interval of the median difference and one verdict per arm
  (`"adopt"`, `"reject"`, `"inconclusive"`), identity required by default (ADR 0117 addendum of 2026-11-11).
- `@karume/runtime/tune`: `wordIdentity` (with `NanPolicy`, `WordIdentity`, `WordMismatch`), the u32 identity
  comparison of two word arrays with NaN read by class or by payload.
- `@karume/models`: `fusionRules` on `gemma.PipelineOptions` (and the mobile QAT pipeline's options, which share
  them), **experimental**: fusion rules built with `defineRule`, passed unchanged as `SessionOptions.fusionRules` to the
  target Session and the drafter Session; the image embedder, the on-GPU PLE gather and the on-GPU greedy selection do
  not get them. It exists to measure a candidate rule on a real decode with the session A/B and may change or go away
  in a minor version. The rule's author owns the evidence for its numbers (ADR 0148). `estimateSessionMemory` plans
  the target and the drafter with the same rules.
- `@karume/models`: `fusionRules` on `moss.PipelineOptions`, `wan.PipelineOptions` (both the Wan2.1 `Pipeline` and the
  Wan2.2 `Ti2vPipeline`) and `anima.PipelineOptions`, **experimental**: fusion rules built with `defineRule`, passed
  unchanged as `SessionOptions.fusionRules` to the Sessions of the image and video graphs — MOSS-Image's `dit_text`,
  `dit`, `dit_skip22` and three VAE decoder graphs; Wan's DiT, VAE decoder chunk graphs (the tile-32 lenders and
  borrowers included) and Wan2.2's VAE encoder; anima's DiT and VAE decoder. The text encoders' Sessions do not get
  them. It exists to measure a candidate rule on a whole generation and may change or go away in a minor version;
  MOSS-Image passes its own rule ahead of the given ones, and Wan and anima pass theirs ahead of them to the VAE
  decoder graphs (next entries). The rule's author owns the evidence for its numbers (ADR 0148). MOSS-Image's
  headroom checks and anima's VAE estimate plan those graphs with the same rules; Wan has no memory estimate.
- `@karume/models`: the MOSS-Image pipeline passes the fusion rule `models/ew_chain` by default to the Sessions of
  `dit_text`, `dit`, `dit_skip22` and the three VAE decoder graphs (not the text encoder's), ahead of any rule given
  through `fusionRules`, and its headroom checks plan with it. The rule folds a run of consecutive f32 elementwise
  nodes into one dispatch and is u32-identical to the unfused plan (its fused-against-unfused check on Vulkan / RTX
  3080 Ti; identical DiT outputs and images on D3D12 / RTX 5070 Ti in Chrome; not run on Metal), so images do not
  change; a 1024², 50-step generation took 7.3 % less time on the RTX 5070 Ti. No option turns it off. `moss.EW_CHAIN_RULE` and `EW_CHAIN_RULE_NAME` export it,
  **experimental**, for code that builds its own Sessions of the family's graphs; giving it in `fusionRules` as well is
  refused as a rule given twice (ADR 0148 addendum of 2026-11-12).
- `@karume/models`: the Wan (2.1 `Pipeline` and 2.2 `Ti2vPipeline`) and anima pipelines pass the fusion rule
  `models/vae_rms_silu` by default to the Sessions of their VAE decoder graphs (Wan's chunk graphs, the tile-32
  lenders and borrowers included; not the DiT's, the text encoders' or Wan2.2's VAE encoder's), ahead of any rule
  given through `fusionRules`, and anima's VAE estimate plans with it. The rule folds the VAE's channel RMS norm and
  the SiLU after it into one dispatch and is u32-identical to the unfused plan (its fused-against-unfused check on
  Vulkan / RTX 3080 Ti; identical outputs and output hashes on D3D12 / RTX 5070 Ti in Chrome), so videos and images
  do not change; on the RTX 5070 Ti in Chrome a steady VAE tile took 5.5 % less time on Wan2.2 and 12 % less on
  anima. It runs on Metal too, where it has not been run and its identity is not known (docs/known-issues.md). No
  option turns it off. `wan.VAE_RMS_SILU_RULE` and `anima.VAE_RMS_SILU_RULE` (the same rule, with
  `VAE_RMS_SILU_RULE_NAME`) export it, **experimental**, for code that builds its own Sessions of those graphs;
  giving it in `fusionRules` as well is refused as a rule given twice (ADR 0148 addendum of 2026-11-12).
- `@karume/runtime`: `I8a8Geometry.skeleton`, an optional field of the i8a8 geometries of a geometry profile
  (`"vec4"`, perf-ledger K-85): the pack loop of the integer GEMM emitted unrolled and, in the i8a8 linear with i8
  weights where `k % 16 == 0`, the shared tiles filled one `vec4<u32>` of global memory per item. The integers
  are the same as without it; only speed differs, and the pipeline key names the form (`k32s…`, `:fill16`). A
  geometry without the field keeps its keys and WGSL byte for byte, and no embedded table carries it.
  `acquireGpu({ geometryProfile })` and `parseGeometryProfileJson` of `@karume/runtime/tune` accept it and
  reject any other value naming the field.
- `@karume/runtime/tune`: every sweep record names the embedded table a Session on that adapter selects
  (`geometryProfile`).
- `@karume/runtime/tune`: `GeometrySweepOptions.geometries` measures only the named candidate geometries (the names
  a record's rows carry), in the order given, so one case can be swept in chunks with a cool-down between calls; the
  default geometry's row is measured as always. A name that is not a candidate of every chosen case, or a name given
  twice, throws before the GPU is touched. The record keeps it in `settings.geometries`; `deriveGeometryProfile`
  reads such a record like any other (ADR 0117 addendum of 2026-11-12, the `geometries` sweep option).
- `@karume/runtime`: `GemmGeometry.form` and `GemmGeometry.decode`, optional fields of the f32 GEMM geometries of a
  geometry profile (perf-ledger K-88). `form` (`"tb-un"` / `"tas-tb-un"`, in the row-count buckets and in `conv2d`)
  is the form of the GEMM skeleton in the vec4 f32-compute kernels of linear / matmul / bmm / conv2d: a thread's
  column quads a workgroup row apart and the K loop emitted unrolled, and with `"tas-tb-un"` also the A tile stored
  k-major. `decode` (`"counter"`, in `conv2d` only) is the im2col decode of conv2d's vec4 implicit GEMM: a per-slot
  counter instead of a division per K tile, and an edge path that checks the input row once per quad. The output
  words are the same as without them; only speed differs, and the pipeline key names them (`:tb-un`, `:tas-tb-un`,
  `:dec`). A geometry without them keeps its keys and WGSL byte for byte; of the embedded tables,
  `nvidia-blackwell` carries them (below).
  `acquireGpu({ geometryProfile })` and `parseGeometryProfileJson` of `@karume/runtime/tune` accept them there and
  reject any other value, the decode outside `conv2d` and either field in `attention`, naming the field.
- `@karume/runtime/tune`: the candidate set `"k88"` of `runGeometrySweep`, an evaluation of those two fields on
  cases of their own that `geometrySweepCases("k88")` lists with their node counts and the unit they count in
  (`censusGroup`): the gemma4 E2B prefill linears at the 768-row chunk (int4 g32), a umT5-XXL feed-forward linear
  (int8), a siglip2 so400m MLP linear (f32), a small-M linear, a square 4,096³ linear and matmul, and the heaviest
  conv2d of a Wan2.2 VAE decoder next and first chunk (int8) and of the anima VAE decoder (f16). Per case it
  measures the geometry the default profile and every registered table give that case, each without the fields,
  with each form and, for conv2d, with the decode alone and with each form. Its record carries the case-set version
  of those cases, and `deriveGeometryProfile` derives no table from it; the other sets, their cases and every
  fingerprint are unchanged. A candidate's name carries its fields as the key spells them (`…:tb-un`, `…:dec`).
- `@karume/runtime/tune`: `sweepCaseSetIds` (the per-family successor of `sweepCaseSetId` — **Breaking**) takes an
  optional candidate set and then returns the case-set versions a sweep of that set records (the same values as
  without it for `quick` / `quick+` / `full`, the evaluation set's own table's for `k88`).
- `@karume/runtime/tune`: `runAttentionRouteBench` takes `onlineTiled` (default false), a measure-first candidate
  for the online int8 attention (perf-ledger K-106): the kernel reading Vᵀ in its own key order, timed against
  `online` in the same rounds (A B B A per round, the median of the per-round ratios), its producer timed beside
  today's in the quantization line, and an identity block (both producers on the same f32 Vᵀ, both kernels on their
  outputs, O and the scales compared word for word). The record is `karume-attention-bench/2`: `settings.onlineTiled`,
  and per shape the optional `onlineTiled`, `tiledVsOnline`, `tiledVsOnlineWithProducer` and `quantization.tiledVt`.
  A Session's online route uses the form only where the device's geometry profile chooses it (next entry); no
  built-in table does.
- `@karume/runtime`: `GeometryProfile.attentionOnline` (optional, `{ keyWords: "tiled" }`) lets a geometry profile
  choose the online int8 attention's tiled key axis (perf-ledger K-106): a Session on that device then reads Vᵀ in
  the kernel's key order at every N (key `…:ktile`, its producer `quantize_rows …:tile64`), bit-identical to the
  other forms by check. `AttentionDeviceFacts.onlineKeyWords` carries the choice: `attentionDeviceFacts(gpu)` reads
  it from the profile a Session on `gpu` runs with (the injected table, else the embedded one), and the memory
  estimate takes it in `EstimateOptions.attentionDevice.onlineKeyWords` to size the quantised Vᵀ (up to 15 words
  more per Vᵀ row; any value but `"tiled"` is refused). No built-in table carries the field, so nothing changes
  without one (ADR 0132 addendum of 2026-11-12).
- `@karume/runtime/tune`: `deriveGeometryProfile` takes attention-bench records as a second input,
  `DeriveGeometryProfileOptions.attentionBench` (`AttentionBenchInput`: the record of `runAttentionRouteBench`
  with `onlineTiled` and `quantization`, a path and its SHA-256), and decides `attentionOnline` from them: the
  tiled key axis only when every shape of every record is identical and every shape of `ATTENTION_BENCH_SHAPES` gains
  at least `minSpeedup` per node, kernel and producer together, from each arm's minimum pass, records of one shape
  combined by geometric mean. Records measured with the wall clock, on another adapter than the sweeps, on other
  kernels or shapes than the current runtime's, or that do not cover the set together are refused. The table gets
  `provenance.attentionBench` (the records and the shape set's id) whenever records are given, with the online
  attention's kernel fingerprint (`kernels`) exactly when the field is adopted; `geometryProfileMismatch` compares
  both (a table carrying the field without them mismatches), and `parseGeometryProfileJson` reads both fields.
  Without records nothing changes (ADR 0117 addenda of 2026-11-12).
- `@karume/runtime/tune`: `ATTENTION_BENCH_SHAPES`, the attention bench's default shapes and the set the
  derivation requires: Wan2.2 TI2V-5B's three attention shapes and MOSS-Image's attention at 1024²
  (`moss-image-1024`: 24 heads, D = 128, S = 4,159).
- `@karume/runtime/tune`: `DeriveGeometryProfileOptions.base`, an existing table of the same adapter whose op
  families the new records do not cover are carried over: its fields and provenance entry of such a family verbatim,
  once the entry's keys are checked against the current runtime (a stale entry throws, naming the family), and,
  without attention-bench records, its `attentionOnline` with its attention-bench block. With a base, the records must
  cover every family they have rows of completely, and a family the base has no entry for must be the default there.
  A carried field gets one verdict line naming the base table and its sweeps. A runtime change that touches one
  family then needs a sweep of that family only (ADR 0117 addendum of 2026-11-12, per op family).
- `@karume/runtime/tune`: `sweepDefaultKernelsIds`, the default table's kernel fingerprints per op family that a
  sweep record carries as its ratio baseline (optionally of a candidate set), and the type `GeometryProfileFamilyIds`
  of both per-family maps; `@karume/runtime`: the types `GeometryProfileFamily` and `GeometryProfileFamilyProvenance`.
- `@karume/models`: `irodori.GenerateRequest.splitRareTokens`, upstream Irodori-TTS's rare-token split: the text —
  never the caption — is encoded without the rare long tokens of the v4 Small tokenizer, which the model tends to
  misread, falling back to shorter pieces. Omitted, it is on when the distribution's tokenizer asset carries the split
  table and off when it does not; `true` without the table is a `ModelInputError`; `false` always gives the unsplit
  encoding. The tokenizer asset reads an optional `rareTokenSplit` key (ADR 0149).
- `@karume/models` (Irodori): the MeanFlow sampler, for upstream's MeanFlow student Irodori-TTS v4.1 Small MF
  (ADR 0150). `pipelineConfig` takes an optional `flowParameterization` (`"rf_velocity"`, the meaning when it is
  absent — the published manifests — or `"meanflow"`); a `"meanflow"` declaration must not carry the RF-only keys
  (`initScale`, `cfgMinT`, `cfgMaxT`, `cfgScales`, `speakerUncondMode`, `cfgGuidanceMode`), which is a parse error.
  Its loop runs one conditional `dit` forward per step over the f32 values of upstream's `linspace(1, 0)` with the
  embedding of the step's interval as the extra `dit` input `delta_embed`, and no classifier-free guidance; `forwards`
  is then the step count (4 by default). The distribution is published as `hdae/karume-irodori-v4.1-small-mf` and
  pinned as `irodori.SOURCES["irodori-v4.1-small-mf"]` (also in `KARUME_SOURCES`); its default preset is `i8` (the
  maintainer's listening), and it references its tokenizer asset, the one with the rare-token split table, at
  `karume-irodori-v4-small` and its duration predictor at `karume-irodori-v4.1-small`.

### Changed

- The anima distributions (`karume-anima`, `karume-anima-extra`): the bundled CircleStone Labs Non-Commercial
  License v1.2 text follows upstream's fix of two section references (`circlestone-labs/Anima@6e0b2da2`,
  2026-11-12) — §4(a)(i) now refers to §2(e) and the survival list of §8(c) to §2(e) and §2(f) — and the cards'
  `license_link` points at that commit. The license version and every other term are unchanged. Both
  repositories received the two files in a card-only upload (their `SOURCES` pins do not move).
- `@karume/models` (Irodori): with a distribution whose tokenizer asset carries the rare-token split table, the
  default encoding of a text that contains one of its rare long tokens changes, as it did upstream (commit
  `82c9980b`), and the generated audio with it. The distributions this version pins carry the table (below); older
  revisions carry none and do not change; `splitRareTokens: false` keeps the previous encoding (ADR 0149).
- The Irodori distributions `karume-irodori-v4-small` and `karume-irodori-v4.1-small`, re-uploaded, with
  `irodori.SOURCES["irodori-v4-small"]` and `irodori.SOURCES["irodori-v4.1-small"]` moved to the new revisions: the
  tokenizer asset carries the rare-token split table, and v4.1-small references it at the v4-small revision that
  carries it. Every container keeps its published bytes — only the tokenizer asset, `karume.json` (its `generator`
  and the tokenizer's size and sha256), the card and v4.1-small's reference revision change (ADR 0149 decision 5).
- `@karume/runtime`: the prefetch form of `rms_norm` and of the RMS → add fusion (rows of a multiple of 256 up to
  4096) rounds `x · inv` before the weight multiplies it. On Metal the form wrote words other than the plain kernel's,
  because the compiler multiplied `x · weight` first. Its keys are `rms_norm:v3:…` and `rms_norm_add:v3:…`; outputs
  on Vulkan are unchanged (ADR 0017 addendum 3).
- `@karume/runtime/tune`: the sweep's `i8a8-linear` cases gain the five Wan2.2 TI2V-5B DiT linear shapes at 33
  frames, an Irodori v4-small small-M guard (M 185) and the same shape at M 256 (13 cases, with the ordinary
  `i8a8-linear-m…` ids), and the `full` set gives that family a grid of its own: the 48 geometries of the other i8a8
  families, then the vec4 skeleton grid (regM 8 / 12 / 16, regN 4 / 8, K tile 16 / 32 / 64, each without and with the
  skeleton) within 16,384 B of workgroup storage — 230 geometries. `deriveGeometryProfile` reads the skeleton in a
  row's `geometryParams` and can adopt it (ADR 0115 addendum decision 14).
- `@karume/runtime`: the embedded tables `nvidia-ampere`, `nvidia-blackwell` and `apple-metal-3` hold
  `i8a8.linear` as three row-count rules (≤ 256, 257〜512, > 512). `nvidia-blackwell` and `nvidia-ampere` take
  them from `full` sweeps of the `i8a8-linear` family on the RTX 5070 Ti and the RTX 3080 Ti (every rule but Blackwell's
  ≤ 256 has the vec4 skeleton and a K64 tile): per bucket ×2.326 / ×1.190 / ×1.195 (Blackwell) and
  ×3.377 / ×1.571 / ×1.406 (Ampere) over the default geometry, and on every case > 512 faster than the geometry each
  table held before (×1.031–×1.072 and ×1.120–×1.603). `apple-metal-3` was regenerated from its own records: rows
  above 512 keep its geometry and rows ≤ 512 run the default geometry until a sweep of the family is taken on an M2 (the
  effect there is not measured). A w4a8 linear whose group length a K64 rule does not divide runs the default
  geometry. Outputs are unchanged, the i8a8 geometries being bit-identical. Every other field of the tables is
  unchanged (ADR 0115 addendum decision 14).
- `@karume/runtime/tune`: `runAttentionRouteBench` measures `ATTENTION_BENCH_SHAPES` by default (MOSS-Image's
  1024² attention added to Wan2.2's three shapes). Its `online` row times the online kernel in the key-axis form the
  route takes on the device and reports it (`keyWords`); with `onlineTiled`, the pair's first arm and the
  quantization line's `quantize_vt` stay in the form N gives, whatever the device's profile chooses.
- `@karume/runtime`: with `linearCompute: "a8"` the memory estimate counts an i8a8 linear's two node temporaries
  (its activations quantized to int8 and their per-token scales), which the Session allocates for the quantize and
  GEMM dispatches of every such linear; they were listed as unaccounted. `workspaceBytes` of graphs with i8- or
  i4-resident linears on that seat moves with them, mostly up (the Wan2.2 TI2V DiT on its online preset by 15.4 MiB
  at 7,920 tokens; where they fit between the existing slots the total stays, and a different placement can even
  lower it). A linear whose weight is borrowed is still counted as a plain one.
- `@karume/runtime`: the memory estimate's `workspaceBytes` (and with it `peakAccountedBytes`) walks the step list
  of the same fusion plan as execution: every fused step, of a built-in or an external rule, is counted as
  execution allocates it — its output and the temporaries its rule declares, with its kernels' reads and writes —
  and the intermediates it folds away are no longer counted. Until now only row-block attention, the linear
  prologue and the attention's absorbed permutes were counted after fusion. The estimate of a graph with other fused
  windows moves — mostly down, as the intermediates those windows fold away leave the count, and up where the
  post-fusion lifetimes place differently or a rule's temporaries outweigh what it folds — and so do the stage needs
  that read it (the MOSS-Image VAE and text-encoder stages and Anima's VAE stage drop by up to about 2 GiB at
  the largest accepted size). A step execution refuses fails the estimate with the same refusal, except for the checks
  recipe derivation makes on a dispatch itself (its workgroup counts, its params), which fail at the first run. `AdmissionReport.unaccounted`
  names what is still not counted.
- `@karume/models`: `gemma.Pipeline.estimateSessionMemory` (and the mobile QAT pipeline's) estimates the target and
  the drafter with the fusion options their Sessions are built with — the preset's or caller's fusion and GEMV knobs
  (`fuseRmsNormAdd`, `fuseLinearStaticQuantize`, `fuseGeluMulStaticQuantize`, `packedStaticQuantize`, `integerGemv`,
  `linearGemvPlanes`, `linearGemvReduce`, `rmsNormReduce`), `attentionRowBlockMaxBytes` and `fusionRules` — and
  with the device's `maxComputeWorkgroupsPerDimension`; until now, of these, it passed only
  `attentionRowBlockMaxBytes`, not the fusion and GEMV knobs or `fusionRules`, so those windows were planned at the
  runtime defaults. Only the target's
  numbers can move: from the drafter's estimate the report takes its resident weights and state, not its run, so the
  drafter's options decide only whether that estimate refuses. On the shipped presets `peakAccountedBytes`, and with
  it `fitCapacity`, do not move; on `i4-fast` of E2B and E4B only the small decode and verify `workspaceBytes` move,
  by at most 92 KiB. The image embedder's estimate no longer
  takes `attentionRowBlockMaxBytes`, which its Session does not get either.

### Fixed

- `@karume/runtime`: `acquireGpu({ subgroups: "available" })` failed on devices whose subgroup size cannot be 32
  (phones with a fixed size of 16: `GpuValidationError: subgroups canary: The subgroup_size attribute (32) is not in
  the allowed range ([16, 16])`), taking the Playground pages and the online-attention presets down with it. Every
  subgroup kernel is written for 32 lanes, so `"available"` now requests the subgroup features only when the adapter
  also reports a subgroup size range that admits 32; where no range is reported and the 32-lane known-answer check
  fails on the granted device, the device is acquired again without the features (a wrong answer also warns once on
  the device). Such a device runs the portable forms, with the same numbers. `subgroups: true` rejects a reported
  range that excludes 32 with `GpuFeatureError` before creating the device (ADR 0132 addendum of 2026-11-14).

### Breaking

- `@karume/runtime` and `@karume/runtime/tune`: `GeometryProfile.i8a8.linear` is `readonly I8a8RowsRule[]`
  (`{ maxRows, geometry }`, the rule form and order of `gemmRows`), selecting the i8a8 linear's geometry by its row
  count; the type `I8a8RowsRule` is exported. `acquireGpu({ geometryProfile })` and `parseGeometryProfileJson`
  refuse a table that holds a single geometry there. Generated tables hold the three buckets ≤ 256 / 257–512 / > 512.
  For i4 resident weights whose group length is not a multiple of the selected rule's K tile, the w4a8 linear runs the
  default geometry. A table saved before this change holds a single geometry there and cannot be read back
  (`parseGeometryProfileJson` refuses the old shape, with no reader for it): sweep again. From then on, a change to
  one family's cases (as the `i8a8-linear` family's cases and bounds changed here) is restored by a sweep of that
  family derived with the stored table as `base` (ADR 0115 addendum decision 14).
- `@karume/runtime` and `@karume/runtime/tune`: a geometry profile's provenance and matching keys are per op family
  (`gemm` — linear / matmul / bmm —, `attention`, `conv2d`, `i8a8-linear`, `i8a8-attention`, `i8a8-conv3d`).
  `provenance` holds `adapter` and `families`, one entry per family its records have rows of (`sweep`, `sha256`,
  `date`, `candidateSet` and `userAgent` of those records, `kernels` and `caseSet` over that family's cases); the single
  fields are gone, `parseGeometryProfileJson` refuses them and `assertGeometryProfile` requires `families`. The sweep
  record is `karume-geometry-sweep/3`: `caseSets` and `defaultKernels` hold one value per family of the planned
  cases, and `deriveGeometryProfile` reads `/3` only and refuses a record without both keys of every family it has
  rows of. `sweepCaseSetId` is replaced by `sweepCaseSetIds`. `geometryProfileMismatch` compares family by family and
  names the family; a family without an entry must be the default. Saved tables and `/2` records need one new sweep;
  after it, a change to one family's kernels or cases invalidates that family's entries only, and a sweep of it
  derived with the stored table as `base` restores the table. The built-in tables are converted with every value
  unchanged (ADR 0117 addendum of 2026-11-12, per op family).
- `@karume/runtime`: `attentionDeviceFacts` takes a `GpuContext`, since it reads the device's geometry profile;
  a plain object with the features, WGSL language features, lane mapping and limits no longer type-checks.
- `@karume/runtime`: `FusionCounts` gains optional keys for the rules of `SessionOptions.fusionRules`
  (`<namespace>/<rule>`, `number | undefined`) next to the built-in counters, which stay present. Code that walks
  every value of the record (`Object.values`, `Object.entries`) now gets `number | undefined`.

## [0.20.0] - 2026-11-10

### Added

- `@karume/runtime`: `SessionOptions.expertCache: { slots, hostBytes? }`, an exact expert cache for `expert_linear`: each
  routed layer keeps `slots` experts on the GPU and loads a missing one on request, through a staging ring of upload buffers.
  `hostBytes` adds a host tier: up to that many bytes of experts held in RAM, filled while the Session reads its weights, so
  a miss it holds is not read from the container again. `Session.expertCache` runs a
  deferred generation run and returns its routing and misses, and its `load`, `touch` and `stats` calls manage the
  experts. Under the option `Session.run`, `enqueue` and `enqueueRead` are refused (ADR 0146).
- `@karume/models`: `expertCache: { slots, hostBytes?, depth? }` on `gemma.PipelineOptions` for Gemma 4 26B A4B. A run that missed an expert
  is run again, so the tokens and logits are bit-identical to every expert resident, at 16 to 128 slots instead of 128.
  `Pipeline.expertCacheReport()` and the type `gemma.ExpertCacheReport` give its counters. It is refused with
  `decodeAhead ≥ 2`, `speculative`, `pleResidency: "gpu"` and `vision`. Prefill chunks shrink to at most
  `⌊slots / 8⌋` rows. `depth` decodes by self-speculation over the cache: each cycle drafts up to `depth` tokens on the
  cache as it is, loads what they picked and verifies them in one run, keeping only exact rows, so the tokens stay those
  of every expert resident at any temperature; `ExpertCacheReport.speculation` gives the cycle counters, and the default
  `chunkBuckets` gain `depth + 1` so the verify runs no pad rows (ADR 0146).
- `expertCache.slots` (runtime and Gemma) also takes an array of one count per routed layer, in layer order: each layer
  keeps its own number of experts, and Gemma's chunk rows and depth bound follow the smallest layer.
  `ExpertCache.slots` and `ExpertCacheReport.slots` are one entry per layer (ADR 0146).
- `@karume/runtime`: parallel-GEMV rows for the dense linears of Gemma 4 26B A4B, the int4 output head included, and width
  2816 in the RMS→add fusion, so `linearGemvReduce: "parallel"` and `fuseRmsNormAdd` now take effect on 26B (ADR 0098 and
  0099 addenda of 2026-11-10). Recipes: 26B gets `i4-gemvpar` and `i4-fast`, its default staying `i4` (ADR 0104 addendum of
  2026-11-10). The distribution `hdae/karume-gemma4-qat` on Hugging Face carries them.

## [0.19.0] - 2026-11-08

### Added

- `@karume/models`: Gemma 4 26B A4B (model `26b`) in the q4_0 QAT line, text only, with every one of its
  128 experts per layer resident in VRAM: about 14.3 GB of weights, so a 16 GB GPU (it ran in Chrome on
  an RTX 5070 Ti with about 0.8 GB to spare). It ships without a drafter, so `speculative` is refused,
  and without its vision tower. The distribution `hdae/karume-gemma4-qat` on Hugging Face carries it
  (ADR 0145).
- `@karume/runtime`: the op `expert_linear`, one routed expert projection whose expert ids come from a
  `topk` and are read on the GPU (no host readback), and the codec `int4-sym-g-f16`, packed int4 with
  one f16 step per group, read by `expert_linear` alone (ADR 0145).
- Exporter: `topk`, `softmax` with an explicit dtype, `sum` with `keepdim`, a rank-1 table indexed by a
  runtime index, and the custom op `karume::expert_linear`, so a mixture-of-experts router and its
  experts export (ADR 0145, ADR 0068 addendum 11).

## [0.18.0] - 2026-11-08

### Added

- `@karume/models`: image input on Gemma 4 12B of the q4_0 QAT line: `vision: true` on
  `gemma.PipelineOptions`, `Pipeline.embedImage`, and image parts in a user message of `Pipeline.chat`
  and `ChatSession.send`. Preprocessing matches upstream's bytes; E2B and E4B come later (ADR 0144).
  The distribution `hdae/karume-gemma4-qat` on Hugging Face carries the vision component.
- `@karume/runtime`: `GenerationRun.bidirectionalRows`, one block of rows that see each other in both
  directions on the sliding layers; runs without it keep their kernels (ADR 0144 decision 3).

- `@karume/models`: `capacity: "fit"` on `Pipeline.chat` and `Pipeline.sequence`, and
  `Pipeline.fitCapacity()`: the largest capacity this device can hold now, settled by one trial
  allocation per candidate (ADR 0083 addendum of 2026-11-06). Opt-in.
- `@karume/models`: `decodeAhead` runs on 12B: on a model without PLE, and with a distribution that
  suppresses tokens, whose GPU selection now masks them (ADR 0142 addendum of 2026-11-06).
- `@karume/runtime`: parallel-GEMV rows for 12B, the int4 output head included, and width 3840 in the
  RMS→add fusion (ADR 0098 and 0099 addenda of 2026-11-06). Recipes: 12B gets `i4-gemvpar` and
  `i4-fast`, its default staying `i4` (ADR 0104 addendum of 2026-11-06); both are in the Hugging Face
  distribution.

- `@karume/runtime` / `@karume/models`: `fullStateStorage: "f16"` stores the full-layer KV in half the memory
  (12B 16 KiB per position, E2B 6 KiB), with no re-export and no GPU feature (ADR 0143). Opt-in, and it changes the numbers
  slightly. It needs an explicit `speculative` on a pipeline with a drafter. In Chrome on the RTX 5070 Ti its kernel check passes.
  In the runtime it is `SessionOptions.fullStateStorage` (and the same option of `estimateGraphMemory`, type `StateStorage`);
  a full slot's depth must be even, and a borrowing context must match its lender.

### Fixed

- `@karume/runtime`: `fitsHeadroom` left its trial allocation on the device under Dawn, so the
  allocation it had approved could fail (ADR 0070 addendum of 2026-11-06).

### Breaking

- `@karume/models/gemma` and `@karume/models/gemma4-qat-mobile`: `ChatMessage` gains `ChatPartsMessage`,
  a user message whose `content` is an array of text and image parts, so `content` on a `ChatMessage`
  (on `ChatSession.turns`, and on `ChatOverflow.turns`, the input of an `onOverflow` policy) is no
  longer always a `string`. Code that reads it narrows with `typeof message.content === "string"`.

## [0.17.0] - 2026-11-06

### Added

- `@karume/models`: a Gemma 4 turn can omit `maxNewTokens` and generate until a stop token or
  until the conversation is full, like llama.cpp's `-n -1` with context shift off
  (`GenerationRequest`, `ChatOptions`, `ChatSessionOptions`, `ChatTurnOptions`; ADR 0083 addendum
  of 2026-11-05). Such a turn closes with the new stop reason `capacity`. `ChatSession` keeps
  `reserveNewTokens` free in its overflow check (default 1024): it decides which history is
  dropped and does not limit the reply. A `capacity` smaller than prompt + reserve fails loudly,
  naming that option.
- `@karume/models`: `gemma.PipelineOptions.attentionRowBlockMaxBytes` caps each row-block temporary
  of attention below the device's binding limit (ADR 0124 addendum of 2026-11-05), so the prefill score
  matrix of a large `capacity` can be split further. It reaches the target and drafter Sessions and
  `estimateSessionMemory`, leaves token sequences unchanged, and trades prefill speed for VRAM. Unset
  by default, which changes nothing.
- `@karume/models`: function calling and thinking in the Gemma 4 chat layer (`gemma.*` and
  `gemma4QatMobile.*`; ADR 0084 addendum of 2026-11-04). `chatPrompt` / `chatTurn` take template
  options `{ tools, enableThinking, preserveThinking }` and messages in the HF / OpenAI shape —
  role `tool` results, assistant `tool_calls`, `reasoning` / `reasoning_content` — rendered as
  upstream `apply_chat_template` does for E2B / E4B and 12B (checked against harvested fixtures,
  ids included). `chatToolResults` is the delta that continues a model turn after a tool call;
  `parseChatResponse` turns a generated turn (ids with their stop token) into
  `{ content, thinking, tool_calls }` as upstream `parse_response` does. `ChatSession` takes
  `tools` / `enableThinking`, its streams carry a parsed `reply` (`"turn"` / `"tool-call"` /
  `"cut-off"`), and `sendToolResults` answers a turn that ended on a call within the same model
  turn, the KV carried over — exactly one result per call, each naming its call by the
  session-unique `tool_call_id` the reply carries (`call_<n>`). What the template renders wrongly
  (ambiguous results, orphan results, calls without results, unbalanced declarations), the legacy
  `tool_responses` field and content parts fail loudly; so does output that is cut or malformed,
  or that holds a number a double cannot hold exactly. Checked end to end on the 12B q4_0 QAT model.
- `@karume/models`: `KARUME_SOURCES` has a type spelled from the family tables, so its JSR
  declaration is no longer `{}`.
- The exporter's model cards (the PyPI package `karume`): one non-endorsement sentence right
  under every card title, naming each upstream and each distinct author once (the
  licence-required sentences of anima and MOSS-Image stay). Mirror READMEs change at their next
  upload.

### Changed

- `@karume/models/gemma`: `ChatSession` parses every turn closed by an EOS token and records what
  the parser read: an answer's content is stripped as the template renders it (the re-render is
  unchanged). **This applies to plain sessions too:** a closed turn the parser rejects (a broken
  or spurious tool call, a structure spelling such as `<|turn>` in the answer) now rejects
  `reply`, rebuilds the KV on the next turn instead of carrying it, and records the model's raw
  text with its special spellings in `turns` (previously the KV was carried and `turns` held the
  streamed text). In a session with tools or thinking the streamed pieces keep the special
  spellings. `dropOldestTurns` drops the oldest whole exchange (up to the next user message — the
  same user / assistant pair in a plain conversation).
- `@karume/models`: importing one helper from the barrel no longer keeps every family's source
  table — the module-scope tables carry `/* @__PURE__ */` (JSR's npm layer emits no
  `sideEffects` field), so a bare barrel import bundles to its import lines.
- `@karume/hub`: parsing a weights entry is linear in its dtype labels (it was quadratic).

### Fixed

- `@karume/runtime`: kernel params reject shapes whose u32 indices would wrap — the flat extents
  of matmul / bmm / linear (`M·K`, `K·N`, `M·N`, batch-multiplied for bmm) and of deform_conv2d,
  and the in-row loops of the row kernels (rms_norm, layer_norm / adaLN, softmax, argmax, topk,
  reduce and the others) where `dim + workgroup size` passes 2^32. The CPU references of
  state_append / readonly attention reject non-integer dimensions.
- `@karume/models`: the Gemma pipeline's `dispose` waits for a `sequence()` still allocating or a
  `fork()` still copying, so neither outlives the Sessions it borrows.
- `@karume/models`: Wan2.1 / Wan2.2 `generate` copies `latents` at the call, so rewriting the
  array while the call waits for an earlier generation has no effect. BiRefNet / Depth Anything
  reject a non-f32 graph output at construction. The tokenizers of anima's T5, umT5 and Wan reject
  an added token whose id is past the vocabulary rows or names the row of another spelling.
- The exporter (the PyPI package `karume`) accepts the integer-valued floats the TS readers accept
  (`4.0`) in reader indices, state windows, counts and the `pipelineConfig` capacity, and its file
  and pipeline patterns match ASCII digits only.

### Breaking

- `@karume/models/gemma`: `GenerationStop` and `ChatStop` gain the reason `"capacity"`. Code that
  switches exhaustively over `reason` follows the new branch. `maxNewTokens` is optional on
  `GenerationRequest`, so code that reads it from a request type handles `undefined`.
- `@karume/models/gemma`: `ChatRole` gains `"tool"` and `ChatMessage` becomes a union of
  `ChatTextMessage` / `ChatAssistantMessage` / `ChatToolMessage` (every one with `content:
  string`). Code that switches exhaustively over a message's `role` follows the new branch.
- `@karume/runtime`: `estimate()` / `estimateGraphMemory()` without `maxStorageBufferBindingSize`
  fail loudly on a decomposed row-block attention whose score S exceeds the WebGPU core default
  (128 MiB) unless `attentionRowBlockMaxBytes` is at most that default — the rule fused attention
  already follows (ADR 0124 decision 7). Pass the device's limit to get a number for such shapes.

## [0.16.0] - 2026-11-04

### Added

- `@karume/models/gemma`: the PLE index schema 4, the form of the q4_0 QAT line of Gemma 4
  E2B / E4B (`karume-gemma4-qat`). It adds a required `groupSize`: one f32 scale per
  `groupSize` consecutive values of a (token, layer) row instead of one per row, so a table on the
  checkpoint's own 4-bit grid (one step per 32 values) is read exactly. The host gather and the
  GPU-resident PLE (`pleResidency: "gpu"`, storage `i4`) both apply each group's scale; schema 3
  is read as before. A schema 4 index without a valid `groupSize`, a schema 3 index that spells
  one, and a grouped `i8` / `i2` index under `pleResidency: "gpu"` fail loudly.
- `@karume/models/gemma`: Gemma 4 12B (text only) as model `12b` of the q4_0 QAT distribution
  `karume-gemma4-qat` (below). Its
  weights are Google's q4_0 quantization-aware-trained checkpoint
  (`gemma-4-12B-it-qat-q4_0-unquantized`) with that checkpoint's own 4-bit grid stored as is,
  for the linear weights and the tied embedding alike (round-to-nearest i4 on `gemma-4-12B-it`
  loses too much — ADR 0128 addendum 2026-11-03); the
  tokenizer and chat template are `gemma-4-12B-it`'s. One preset, `i4`. It has no per-layer embeddings (PLE): its graph takes no `per_layer_inputs` and its
  container carries no PLE assets, and admission settles which kind a distribution is from both
  declarations (a mix of the two fails loudly). For such a model `pleResidency` and
  `maxResidentPleBytes` are refused as input errors before any weight part is fetched. 12B ships
  its own tokenizer, `gemma-4-12B-it`'s.
- `PipelineConfig.chatDialect` (`@karume/models/gemma`, also `@karume/models/gemma4-qat-mobile`) and its
  type `ChatDialect`: the chat template a model follows — `"gemma4"` (E2B / E4B; the default when
  the key is absent) or `"gemma4-unified"` (12B, whose generation prompt ends with an empty thought
  channel when thinking is off). It rides on `Pipeline.tokenizer`, so `chatPrompt` / `chatTurn`
  render the template of the model the tokenizer serves. An unknown dialect fails loudly, in the
  config parser and in the tokenizer constructor alike.
- `PipelineConfig.suppressTokens` (`@karume/models/gemma`): token ids the model never generates,
  from upstream `generation_config.json` `suppress_tokens` (12B: `<image|>` / `<audio|>`). Their
  logits are `-Infinity` before every token selection — greedy, sampling and the speculative
  acceptance — as HF `generate()` does in greedy and sampling. A request cannot lift it. When
  declared, the GPU-side greedy selection is not used (it reads the raw maximum) and decode reads
  the logits on the host. E2B / E4B declare none; their manifests and outputs are unchanged.
- `PipelineOptions.decodeAhead` (`@karume/models`, the Gemma pipelines; default `1` = off): the decode run-ahead. With
  a depth `d ≥ 2`, a greedy turn (temperature 0, no repetition penalty or logit bias) runs up to `d` decode steps in one
  GPU batch, each step fed the token the previous step selected on the GPU, and reads the `d` selections back at one
  fence. Generated token ids are identical to `d = 1`; a batch that meets a stop token has already computed the steps
  after it, which are discarded. It needs `pleResidency: "gpu"` and a model with PLE whose distribution suppresses no
  token (Gemma 4 12B has neither), and cannot be combined with `speculative` — each refused as an input error before
  any weight part is fetched — and `d` must not exceed the KV ring's sliding slack (8 for the published
  Gemma 4 graphs; checked when the first conversation is opened). Turns that do not decode greedily, and pipelines built
  with `onRunDiagnostics`, decode one step per batch as before. Each turn's `GenerationStop.decodeAhead` (also on a
  `ChatStop` closed by a stop string) records the depth, the batches it ran (`0` = the run-ahead was not taken) and the
  steps they computed; its type `GenerationDecodeAhead` is exported from `@karume/models/gemma`. On an Apple M2 under
  Chrome, mobile QAT E2B at depth 4 decoded about 22.8 → 20.65 ms per token (ADR 0142).
- `GenerationRun.chain` (`@karume/runtime`, default `false`): a run with `commit: "deferred"` may be chained onto the
  rows already awaiting commit on its context instead of being refused. It is placed at the end of the uncommitted range
  (reserved when it is issued); several chained runs may be unsettled together only inside one `BatchScope`; the whole
  uncommitted range is bounded like one deferred run of that many rows (`≤ slidingSlack` with sliding slots,
  `≤ chunkLength`); and one `context.commit(rows)` folds the whole chain. `chain` without `commit: "deferred"` fails
  at issue, and every refusal for runs that do not pass `chain` is unchanged (ADR 0142 decision 1).
- `SessionOptions.integerGemv` (`@karume/runtime`, default `false`; requires `packedStaticQuantize: true`, rejected
  without it): the mobile QAT decode linears at the measured mobile QAT Gemma 4 E2B shapes (i2 gate / up and down of the KV-shared
  layers, i4 o and the own-KV layers' down) run on an integer GEMV that sums the products of the weight codes and the
  packed int8 activation codes exactly per group and applies the scales once in a fixed order. Outputs change relative
  to the parallel GEMV (exact against its TS mirror). The manifest vocabulary `SessionSpec` (`@karume/hub`) gains the
  same optional boolean, and the Gemma pipelines (`@karume/models`) take it from a quant's `session` or as an explicit
  option; no preset declares it, and a reader without the key rejects a manifest that declares it. On an Apple M2 under
  Chrome, mobile QAT E2B `i4-fast` decoded about 27.8 → 22.8 ms per token (ADR 0140).
- `SessionOptions.linearGemvPlanes` (`@karume/runtime`, default `false`; needs no other option): an i2 linear with f32
  activations at a measured shape — today only the mobile QAT Gemma 4 E2B lm_head (262144 × 1536) — runs on a byte-plane GEMV
  (an exact decode of the i2 codes; only the addition order and the channel scale applied once after the sum differ from
  the reference op). Outputs may change relative to the sequential GEMV. `SessionSpec` (`@karume/hub`) and the Gemma
  pipelines carry the key as for `integerGemv`; no preset declares it. On an Apple M2 the kernel ran about 2987 →
  2393 µs (median); the end-to-end decode did not change measurably (ADR 0141).
- `@karume/models/gemma`: the PLE index schema 5, a bf16 `values` table with no scales (no
  `scales` and no `groupSize` — either key fails loudly, and schema 3 / 4 do not accept `bf16`).
  The host gather widens each value to f32 exactly and applies the embed scale; the GPU-resident
  PLE binds the table with the runtime's bf16 codec. A bf16 table is larger than the binding limit
  of many devices (E2B 4.70 GB, E4B 5.64 GB), where `pleResidency: "gpu"` fails loudly. The
  exporter (`karume.ple`) writes schema 5 for `storage="bf16"`; the bytes of schema 3 / 4 indexes
  are unchanged.
- The q4_0 QAT line of Gemma 4, `karume-gemma4-qat` (read by `@karume/models/gemma`; published
  on Hugging Face as `hdae/karume-gemma4-qat`, pinned as `gemma.SOURCES["gemma4-qat"]`, also in
  `KARUME_SOURCES`): Google's q4_0 quantization-aware-trained E2B / E4B / 12B on their own int4 grid
  (group 32 — the linears, the tied embedding and, for E2B / E4B, the PLE in index schema 4), each
  with its QAT multi-token-prediction drafter on the same grid, so `speculative: {}` works for all
  three models. Default preset `i4`; E2B / E4B also have `i4-gemvpar` / `i4-fast` (parallel GEMV,
  RMS fusion and fused attention over the same weights — the session flags of the regular line's
  former int4 presets). This is the int4 line of Gemma 4 E2B / E4B for `gemma.Pipeline` now that
  the regular line ships `bf16` alone (Breaking, below). The E2B / E4B
  tokenizers are the regular `-it` models' (with the 2026-11-03 fixes below).

### Changed

- The E2B / E4B tokenizers move to Google's glitch-token fixes of 2026-11-03
  (`google/gemma-4-E2B-it@4adf1574`, `google/gemma-4-E4B-it@4ecc2ba6`; `tokenizer.json` only —
  E2B drops 267 BPE merges and renames id 249788 to `<glitch_pruned_249788>`, E4B drops 253).
  E2B and E4B no longer share one tokenizer file: each model of `karume-gemma4`,
  `karume-gemma4-qat` and `karume-gemma4-qat-mobile` ships its own
  `<model>/tokenizer/tokenizer.json`. The mobile QAT line, whose upstream repositories have not
  received the fix, now takes its tokenizer from the regular `-it` repositories at the same
  commits; its weights and configuration still come from the mobile repositories, unchanged.

### Fixed

- `@karume/runtime`: a session could not borrow a bf16-resident weight through `sharedWeights` —
  the borrower expected the uncompressed class and the build failed with "the consuming residency
  class is not compatible with the lender's". The borrower now follows the lender's plan as for
  f16. This is what lets the Gemma 4 E2B drafter run next to the `bf16` preset.

### Breaking

- `@karume/models/gemma4-qat` is renamed `@karume/models/gemma4-qat-mobile` (barrel
  namespace `gemma4QatMobile`, diagnostics `gemma4QatMobile.Pipeline: …`), and the mobile QAT
  distribution becomes `karume-gemma4-qat-mobile`. Its `SOURCES["gemma4-qat-mobile"]` (also in
  `KARUME_SOURCES`) pins `hdae/karume-gemma4-qat-mobile`; the name
  `karume-gemma4-qat` now means the q4_0 QAT line above (ADR 0097 addendum 10).
- The regular `karume-gemma4` distribution ships E2B and E4B only (12B moved to the
  q4_0 QAT line), each with one `model` container (`model/model.bf16.krm`) and one preset,
  `bf16` — the checkpoint's original bf16 weights, the per-layer embeddings included (PLE index
  schema 5) — which is the default (ADR 0128 addenda 2026-11-04). **The presets `i4` /
  `i4-gemvpar` / `i4-fast` are removed**: selecting one by name fails with the manifest's list of
  presets. Against the original model they lost clearly more than the q4_0 QAT line's `i4` (KL on
  the long golden case 0.71 / 0.62 for E2B / E4B, against 0.26 / 0.28); for int4 weights use
  `karume-gemma4-qat` (Added, above). On an RTX 3080 Ti `bf16` decoded about 3–4× slower than the
  removed `i4-fast` (E2B 24.1 vs 6.5 ms per token, E4B 42.3 vs 13.0) and peaked at about 4.5 GiB
  (E2B) / 9.2 GiB (E4B) of GPU memory. The E2B MTP drafter is unchanged (int8, the same container
  bytes); its graph now declares the shared table it borrows as bf16, the target's storage.
- The Hugging Face repository `hdae/karume-gemma4-qat`, which holds the mobile QAT line that 0.15.1
  published, moves to `hdae/karume-gemma4-qat-mobile`, and the q4_0 QAT line is published under
  the freed name `hdae/karume-gemma4-qat`. The revision that 0.15.1's `gemma4Qat.SOURCES["gemma4-qat"]`
  pins is then not found under the name 0.15.1 reads, so **0.15.1 is yanked**; use this release.

## [0.15.1] - 2026-11-01 [YANKED]

### Added

- `@karume/models/moss` (barrel namespace `moss`): MOSS-Image text-to-image —
  `Pipeline.fromPretrained` over the distribution `karume-moss-image`, `generate` from a prompt
  string (every knob left out takes the manifest's default: 1024 × 1024, 50 steps, guidance 3,
  shift 5, the empty negative prompt), `imageToRgba`. The default preset is
  `f32+dit8-a8-attn8-online` (int8 transformer, int8 activations, online attention); `f32+dit8` is
  its reference. The distribution includes the Qwen3.5-9B text encoder (its text tower, int8) as the
  component `text_encoder` and its tokenizer, and the FLUX.2 VAE decoder (f32, untiled). The
  distribution is published on Hugging Face as `hdae/karume-moss-image`: pass
  `moss.SOURCES["moss-image"]` (also in `KARUME_SOURCES`), or a local directory built by the recipe
  (`dist.py --pipeline moss-image`) as a source handle (ADR 0138 addenda of 2026-11-01).

- `SOURCES` on `@karume/models/gemma4-qat` (barrel `gemma4Qat.SOURCES`, also in `KARUME_SOURCES`):
  the fixed mobile QAT distribution is published on Hugging Face as `hdae/karume-gemma4-qat`
  (models `e2b` and `e4b`, the manifest's default `e2b`; both default to the preset `i4-fast`). Pass
  `gemma4Qat.SOURCES["gemma4-qat"]` to `gemma4Qat.Pipeline.fromPretrained`, whose error for an
  omitted `ref` now names this entry (ADR 0097 addendum 9).

- `SessionOptions.fuseGeluMulStaticQuantize` (`@karume/runtime`, default `false`) folds an adjacent
  f32 `gelu_tanh → mul → static_quantize` — Gemma 4 QAT's per-layer-input gate, `[1, M, 256]` with
  M ≤ 8 (decode and speculative verification) — into one dispatch (perf-ledger K-48 step 1b).
  Outputs are u32-identical to the unfused chain (measured on Vulkan / NVIDIA; not guaranteed on
  unverified GPUs — `false` returns to the unfused path). `FusionCounts` (`lastRunFusions`) gains the
  counter `geluMulStaticQuantize`. The manifest vocabulary `SessionSpec` (`@karume/hub`) gains the
  same optional boolean, and the Gemma pipelines (`@karume/models`) take it from a quant's `session`
  or as an explicit option; a reader without the key rejects a manifest that declares it.
- `attentionDeviceFacts(gpu)` and its type `AttentionDeviceFacts` (`@karume/runtime`): the device
  facts that decide the online attention route, as Session construction reads them. Pass the result
  as `EstimateOptions.attentionDevice`, which an estimate with `attentionScoreStorage: "none"`
  requires, so the estimate counts the route the Session takes (ADR 0132 addendum of 2026-10-28).
- The op `group_norm` (`@karume/runtime`) and its export (the PyPI package `karume`): GroupNorm
  (`x[N,C,…]` with a per-channel affine, f32) runs as one node whose statistics are two passes per
  group over a fixed reduction tree. The exporter preserves `aten.group_norm`, so a model with
  `nn.GroupNorm` — also over symbolic spatial axes — exports where it failed before as an
  unsupported `native_group_norm` (`docs/ir-v2.md`; ADR 0138 decision 7).
- The op `gated_delta_scan` (`@karume/runtime`) and its export (the PyPI package `karume`, custom
  op `karume::gated_delta_scan`): the Gated DeltaNet recurrence in its value form (prefill) —
  `q`, `k`, `v`, `g` (log decay), `beta` → `o`, f32, empty attrs, the length axis may be symbolic,
  and value heads read key heads by the divisible head broadcast of attention's GQA. The GPU runs
  head dims `dk = dv = 128` and rejects others when the Session is built; the CPU reference keeps
  the full semantics. A carried state (the decode form) is not in the vocabulary yet
  (`docs/ir-v2.md`; ADR 0135).

### Changed

- The gemma4-qat distribution recipe's default preset `i4-fast` (E2B and E4B) declares
  `fuseGeluMulStaticQuantize: true`, so a distribution it builds needs 0.15.1 to be read (0.15.0
  rejects the key; the distribution is published on Hugging Face as `hdae/karume-gemma4-qat` with
  this release, built this way). Generated tokens are
  identical; on an RTX 3080 Ti under Node the GPU time per decode token drops by about 0.12 ms
  (E2B, 5.96 → 5.84) and 0.17 ms (E4B, 10.02 → 9.85).
- `static_quantize` and the GEMV's fused static-quantize epilogue (`@karume/runtime`, the Gemma 4
  QAT path) propose the quantization level with one division by the scale and confirm it against
  the two neighbouring boundaries, falling back to the previous binary search when the check fails
  (perf-ledger K-97). Outputs are bit-identical; the pipeline keys move to `static_quantize:v2:…`
  and `…:static-quantize:v2`. On an RTX 3080 Ti under Node the GPU time per decode token of QAT
  `i4-fast` drops by about 0.20 ms (E2B) and 0.25 ms (E4B).
- The 256-wide `rms_norm` and the RMS → add fusion (`@karume/runtime`, every family) load their
  weight and row operands into registers before the reduction and run a constant number of output
  trips, on rows whose width is a multiple of 256 up to 4096 (perf-ledger K-99; ADR 0017 addendum 2,
  ADR 0099 addendum of 2026-10-31). Outputs are bit-identical; those shapes take the pipeline keys
  `rms_norm:v2:f32:lastdim:wg256:trip<n>` and `rms_norm_add:v2:…:trip<n>:…`, and every other width
  keeps its key and WGSL. On an RTX 3080 Ti under Node the GPU time per decode token of Gemma 4 E2B
  `i4-fast` drops from 5.79 to 5.42 ms, and QAT E2B from 5.99 to 5.64 ms; on an RTX 5070 Ti in
  Chrome (D3D12) by 0.34 and 0.39 ms.
- Online int8 attention (`@karume/runtime`, ADR 0132) accepts any key length: a key length N that is
  not a multiple of 4 pads the int8 Vᵀ rows to `ceil(N/4)` words (pipeline keys
  `attention_online:…:kpad` and `quantize_rows:…:pad` — ADR 0132 addendum of 2026-10-27) instead of
  falling back to the three dispatches. Other head widths, and devices with neither reduction form,
  still fall back to the three dispatches, whose int8 ③PV needs `N % 4 == 0`. Shapes with
  `N % 4 == 0` keep their WGSL and pipeline keys.

## [0.15.0] - 2026-10-31

### Added

- `acquireGpu`, `readAdapterLimits` and `runGeometrySweep` (`@karume/runtime`,
  `@karume/runtime/tune`) take an optional `gpu` (`AcquireGpuOptions.gpu`, a `GPU` instance) and
  request the adapter from it instead of `navigator.gpu` (ADR 0127). Node applications pass a
  WebGPU implementation here (e.g. Dawn through the npm package `webgpu`: `create([])`) without
  defining `navigator.gpu` themselves; browsers and Deno leave it unset.
- `geometrySweepCases()` (with its element type `GeometrySweepCase`) and `sweepCandidateKernelsId(rows, dp4a)`
  (`@karume/runtime/tune`): the sweep cases as id and op, and the candidate fingerprint of a record
  merged from per-case `runGeometrySweep` calls, recomputed over the merged rows so that
  `deriveGeometryProfile` accepts it (ADR 0117 addendum of 2026-10-28).
- `ResidentTensor.clear()` (`@karume/runtime`): sets a resident tensor to zero on the GPU
  (`clearBuffer` in its own submit, in queue order like `write`; ADR 0054 addendum of 2026-10-26).
  Besides the disposed and device-lost guards of `write`, it throws `ResidentTensorError` while an
  issued run / enqueue or a pending `finishAndRead` uses the resident.
- The geometry sweep (`@karume/runtime/tune`) measures conv3d on int8 activations: 14 cases from the
  Wan2.2 TI2V-5B decoder at tile 16 and 32 under a new sweep op (see **Breaking**), from which
  `deriveGeometryProfile` fills `i8a8.conv3d`. The default sweep (`runGeometrySweep` without `ops`)
  runs these cases too, so it takes longer. Two of the tile-32 cases bind about 256 MiB each: on a
  device whose `maxStorageBufferBindingSize` is lower, every candidate fails on them and
  `i8a8.conv3d` stays the default.
- A third embedded geometry profile, `nvidia-ampere` (adapters `nvidia` / `ampere`, swept on an RTX 3080 Ti
  under Node + Dawn; ADR 0115 addendum decisions 10 and 11). On those adapters five classes take a
  faster tile geometry than the default (geometric mean over each class's sweep cases): the i8a8
  linear ×1.170, the fused f32 attention ③PV ×1.113 and 129–256-row GEMMs ×1.114 (decision 10), and
  conv3d on int8 activations (`i8a8.conv3d`) ×1.339 over its 14 cases and the ①QK stage of the i8a8
  fused attention (`i8a8.attentionQk`) ×1.103 over its four cases (decision 11); every other class
  keeps the default, and outputs are bit-identical to the default. On that GPU the Wan2.2 default
  preset's VAE decoder chunks at tile 16 run ×1.342 (first) / ×1.204 (next) faster by median GPU
  time than with the default profile (74.66 vs 100.17 ms / 212.79 vs 256.15 ms; measured 2026-10-26). The ①QK geometry
  acts on the three-dispatch fused attention that stores its scores — `attentionScoreStorage` other
  than `"none"` (as in anima's and Wan2.1's practical presets), and `"none"` on shapes the online
  kernel does not take — and on the dp4a canary's compile, not on Wan2.2's online route; no
  end-to-end run was measured with it. `apple-metal-3` takes the default `i8a8.conv3d` (its sweeps
  have no conv3d case); `nvidia-blackwell` is re-derived (see **Changed**).
- `karume-gemma4` carries the regular Gemma 4 E4B (model `e4b`, presets `i4` (its default),
  `i4-fast` and `i4-gemvpar`; no drafter) next to E2B, which stays the default model. E4B's presets
  copy E2B's bundles and their speed is not measured yet (perf-ledger K-59). The two models share one
  tokenizer file (`shared/tokenizer/`). The recipe records E4B's greedy golden over 10 continuation
  steps instead of 16: one case's 11th step has a top-1 / top-2 logit margin under the recipe's floor.
- Online int8 attention (`@karume/runtime`, ADR 0132): `attentionScoreStorage: "none"` (with
  `attentionCompute: "a8"`) runs fused attention as one kernel per block of query rows that never
  stores the score matrix. Heads of width 64 or 128 and key lengths that are multiples of 4; other
  shapes fall back to the three dispatches. On devices with subgroups the kernel uses a subgroup
  reduction that is bit-identical to its portable form; it relies on a linear mapping of lanes onto
  subgroups, which `acquireGpu` measures on the device (`GpuContext.subgroupLanesLinear`), and runs
  the portable form where the mapping does not hold. `acquireGpu({ subgroups: "available" })`
  requests the subgroup features only when the adapter has them (`true` still rejects their
  absence). The estimate (`estimateGraphMemory`, `PreparedModel.estimate`) with
  `attentionScoreStorage: "none"` needs `EstimateOptions.attentionDevice` (whether the device has
  subgroups, and its `maxComputeWorkgroupStorageSize`) and fails without it, whatever the graph.
  The manifest vocabulary (`@karume/hub`) accepts the value; the preset name token is `online`.
- Wan2.2 ships a third preset, `f16+dit8-a8-attn8-online` (same weights as the s16 preset): at
  1280×704×121 one DiT forward on an RTX 3080 Ti takes about 16–19 s instead of 24–29 s, with the same
  step-1 error against the reference preset as the s16 preset (relRMS 0.042 vs 0.044 at 33 frames).
  Its transformer and attention are what the new default preset (below) runs; `quant:
  "f16+dit8-a8-attn8-s16"` still selects the previous default.
- conv3d on int8 activations (`@karume/runtime`, ADR 0133 and its addenda of 2026-10-26 (channel-major
  quantiser, conv3d geometry)): `convCompute: "a8"` quantises the input of a conv3d once per input
  pixel over its channels, in one dispatch that reads the input channel-major as stored, and reduces
  each tap with an integer dot product against int8-resident weights (the conv counterpart of
  `linearCompute: "a8"`; a TS mirror reproduces the GPU at atol = 0). The GEMM takes its tile
  geometry from the adapter profile's `i8a8.conv3d`. It applies to conv3d nodes with int8 weights,
  `groups == 1` and `Cin % 4 == 0`; other nodes keep the f32 path and their pipeline key shows it.
  The manifest vocabulary (`@karume/hub`) accepts the key; the Wan family hands it to the VAE
  decoder Sessions; the preset name token is `conv8`.
- Wan2.2 ships two more presets with the VAE decoder in int8 storage: `i8` (f32 compute — the
  reference of the int8 decoder) and `i8-a8-attn8-online-conv8` (the online bundle with the
  decoder's 3-D convolutions on per-pixel int8 activations). **`i8-a8-attn8-online-conv8` is the
  default preset** (the maintainer's visual check of 8 clips at 1280×704×33 against the online preset
  showed no difference; the VAE stage of such a clip takes 87 s instead of 168 s on an RTX 3080 Ti,
  the whole clip 533 s instead of 611 s, measured 2026-10-23 before the later speed-ups; the download is 0.5 GB smaller). `quant:
  "f16+dit8-a8-attn8-online"` selects the f16 decoder. The exporter's `wan.export_vae --dtype i8`
  writes the int8 decoder into the model's int8 series.
- Wan2.2 decodes in 32-latent tiles on request (`@karume/models/wan`, ADR 0134):
  `wan.GenerateRequest.vaeTile: 32` (default 16) runs a second decoder chunk-graph pair that holds
  no weight bytes and borrows the 16-tile pair's resident weights, so 1280×704 is decoded in 2×3
  tiles instead of 4×7. The decoder stage then needs about 9.4 GiB on the device (the 10 GB class
  keeps 16; it is never chosen automatically), and its time is 0.70–0.83× of tile 16 on an RTX
  3080 Ti with the default preset (measured 2026-10-23). The two weightless containers (`vae_decoder_first_32` /
  `vae_decoder_next_32`, about 0.1 MB each) are part of every Wan2.2 preset; a preset without them
  rejects the knob. `onRunDiagnostics` reports the running pair as `vae_decoder_first_32` /
  `vae_decoder_next_32`. The exporter's `wan.export_vae --tile 32 --shared` writes the pair and
  `wan.vae_tiling --tile 32` the tile references (`vae_tiles.<case>.t32.safetensors`).
- bf16 weight storage is executed (`@karume/runtime`). A weight stored as bf16 stays resident
  packed two per 32-bit word and is expanded in the kernel by a bit cast, under the same eligibility
  rule as f16 (the weight slot of the fused kernels; everything else is expanded to f32 at load).
  `capabilities().storage` lists `bf16`. Until now a bf16 initializer was accepted by the container
  format but rejected at `prepareContainer`.
- The exporter writes bf16 storage (`weight_dtype="bf16"` and per-tensor overrides) under the same
  rule as f16: a weight is stored as bf16 only when the `f32 → bf16 → f32` round trip is bit-exact;
  `karume.quantize.round_weights_to_bf16` rounds a model before the references are captured. It
  rounds only what the checkpoint carries (the tensors of `state_dict()`): non-persistent buffers
  computed at init, such as RoPE's `inv_freq`, stay f32 as upstream computes them.
- Every Anima model (`hdae/karume-anima` and `hdae/karume-anima-extra`) gains the preset `bf16`:
  all four components stored as bf16 — the upstream checkpoint's own values, bit for bit — with f32
  compute, the same download size as `f16`. The other presets, their files and the default are
  unchanged; the text encoder and the VAE are shared, the DiT and the text conditioner are per
  model. Both distributions are re-uploaded with the release.
- `nodeCacheStorage(root)` in `@karume/hub/node`: a `CacheStorage` on the Node.js file system for
  the fetch layer behind the Hugging Face source. Node has no Cache API, so until now a Node
  application could read a local distribution but not load from the hub; pass the result as
  `caches` to `loadManifest` / `fetchAssets` / `prefetchAssets` / `openAsset`, and to
  `clearHubCache` to clear it. Entries are written to a temporary file and renamed into place, so an
  aborted or failed transfer never replaces a complete entry. It implements what the fetch layer
  uses (`open` / `has` / `delete` / `keys`, and `match` / `put` / `delete` / `keys` on a cache,
  without query options); `add`, `addAll`, `matchAll` and `caches.match` reject.
- `@karume/runtime` warns once per device when a Session requests int8 activations
  (`linearCompute` / `convCompute` / `attentionCompute: "a8"`) on a device whose WGSL language features lack
  `packed_4x8_integer_dot_product` (dp4a). The integer dot products then run emulated — same numbers,
  no speed-up, slower on Apple Metal — and the warning names the way out: the preset with the same
  weights and no activation quantization, or `"f32"` for the knob. Nothing falls back
  automatically. Default presets are unchanged; the rule for choosing them and the three manifest
  constraints the distribution gate now checks are in ADR 0128.
- `runAttentionRouteBench` (`@karume/runtime/tune`): times the two a8 routes of fused attention — S stored
  in f16 over three dispatches, and the online kernel — at given shapes (default: Wan2.2 TI2V-5B self- and
  cross-attention) with the kernels, row blocks and variants production picks on the caller's device, and
  returns a JSON record (`karume-attention-bench/1`). A diagnostic; it chooses nothing and changes no profile.

### Changed

- The embedded `nvidia-blackwell` geometry profile (`@karume/runtime`) is re-derived from two full
  sweeps of the current kernels on an RTX 5070 Ti (Chrome 156, unquantised timestamps), replacing the
  2026-09/10 records. Against the default geometry it takes conv2d's 32-row tile ×1.064, the i8a8
  linear ×1.148, the ③PV stage of the i8a8 fused attention ×1.142 and conv3d on int8 activations
  (`i8a8.conv3d`) ×1.346 over its 14 cases (geometric means over each class's cases); GEMMs of
  129–512 rows and the ①QK stage of the i8a8 fused attention return to the default. Outputs are
  bit-identical to the default on every sweep row. Only `nvidia` / `blackwell` adapters change.
- The packages are developed and tested on Node 24 with Dawn instead of Deno (ADR 0127). Node
  applications can use them: pass the WebGPU implementation as `acquireGpu({ gpu })` (see
  **Added**) and read distributions with `@karume/hub/node`. Deno users keep importing from JSR;
  that path is smoke-tested on each release instead of being covered by the full test suite.
  Browsers see no change.
- Session construction (`createSessionFromContainer`, `@karume/runtime`) waits less while it uploads
  the weights (ADR 0108 addenda 13 and 14). Each initializer's error scopes are awaited at the end of
  its part, in initializer order, instead of before the next block is read — the first failing
  initializer is still the one reported, and a part stops uploading once a failure is known — and
  the weight supply reads up to 2 blocks ahead of the block being uploaded, across part boundaries,
  so the next part is read while the current one is fenced. The GPU receives the same writes in the
  same order (bit-identical). On an RTX 3080 Ti under Node + Dawn, from a local mirror, the two
  builds of a Wan2.2 request (DiT + umT5) take about 0.4 s less from the deferred scopes and about
  3.1 s less from the read-ahead (with per-block sha256; 0.7 s and 1.6 s without it — the median of
  8 paired runs per build). `SessionBuildStats.uploadFenceMs` now includes the wait for the error
  scopes at the end of each part. The read-ahead changes what a custom source must accept and what
  host RAM the build holds (see **Breaking**).
- Gemma Sessions (gemma4 / gemma4-qat, `@karume/models`) submit at most 128 dispatches per chunk by
  default: without a `submitPolicy` option they take the runtime's default policy with
  `maxChunkSize: 128`; a `submitPolicy` passed by the caller still overrides it, and the runtime's
  own default is unchanged. Outputs are bit-identical. On an RTX 3080 Ti under Node the E2B
  `i4-fast` decode takes 6.73–6.85 ms of wall time per token instead of 9.27–9.45 ms (with the GEMV
  change below in both).
- The parallel GEMV of the gemma4 decode stages its activation in workgroup memory on the shapes
  where that measured faster — 32 lanes with K ≥ 2048 (E2B's `o`, `o_full` and `down` projections
  and E4B's of the same role) — so each run of the activation is loaded once per workgroup instead of
  once per lane. Outputs are bit-identical; the pipeline key of those shapes gains the suffix
  `:staged-x`, and the existing kernels' WGSL is unchanged. On an RTX 3080 Ti under Node the E2B
  `i4-fast` decode takes 5.62–5.72 ms of GPU time per token instead of 6.12–6.19 ms.
- The decode kernels of states-form attention run faster with outputs unchanged (`@karume/runtime`,
  Sessions with `stateAttentionReduce: "parallel"` or `"parallel-fused"`, such as the gemma4 /
  gemma4-qat presets that declare it — ADR 0067 addendum of 2026-10-27). On the full-attention
  layers of the selected shapes (Gemma 4 E2B in decode and speculative verify, MiniCPM5 in
  decode), the D-parallel QK kernel serves all the query heads of one kv head in one workgroup and
  reads each K element once; the KV-parallel PV kernel and the fused row statistics + PV
  kernel issue the V loads of 8 columns before their multiply-adds. Outputs are bit-identical
  (checked word for word under Vulkan and D3D12); the folded QK has its own pipeline key
  (`attention_state_qk:v1:f32:wg8x16:par:fold8:gqa`), and the PV keys moved to
  `attention_state_pv:v2:…` / `attention_state_stats_pv:v2:…`. On an RTX 3080 Ti under Node, per
  dispatch on the E2B full layers the QK kernel is ×1.81 / ×3.24 / ×6.12 and the PV kernel ×1.94 /
  ×2.46 / ×2.51 faster at 1K / 4K / 16K tokens of context — an estimated 0.5 / 1.2 / 4.7 ms less GPU
  time per decode token (decode time per token was not re-measured). Gemma 4 E4B keeps the
  previous QK kernel: its folded form was faster but not bit-identical under D3D12.
- Reductions over a non-last axis (`sum` / `amax` / `amin`) split each output over 16 threads that
  walk aligned subtrees of the same summation tree (ADR 0035 addendum of 2026-10-26). Outputs are
  bit-identical; the pipeline key gains the split (`reduce:v2:<op>:<from>><to>:axis:s16:wg256`). On
  an RTX 3080 Ti under Node the axis reductions of one Wan2.2 VAE decoder chunk at tile 16 take
  0.62 ms (first) / 1.50 ms (next) of GPU time instead of 5.91 / 7.10 ms, and those of anima's VAE
  decoder 2.90 ms instead of 5.28 ms.
- The Wan VAE decoders (Wan2.1 and Wan2.2) zero their causal caches at each tile on the GPU with
  `ResidentTensor.clear()` instead of host writes of zero arrays (ADR 0118 addendum of 2026-10-26):
  the per-tile `writeBuffer` (about 446 MiB on Wan2.2 at tile 16, 0.58 GiB on Wan2.1) and its staging
  are gone. Outputs are bit-identical. On an RTX 3080 Ti under Node (Wan2.2 default preset, tile 16;
  28 tiles × 2 passes in one process, the two paths alternating tile by tile) a tile takes about
  164 ms less (the median difference of adjacent tile pairs; faster in 54 / 54 pairs), and the zero
  call 2.2 ms of host time instead of 110.3 ms (median).
- The Wan DiT's small ops are fused (ADR 0040 addenda of 2026-10-24, 2026-10-25 and 2026-10-26).
  Outputs are bit-identical. `FusionCounts` (`lastRunFusions`) gains the counters `gatedResidual`,
  `linearPrologue`, `attentionPermute` (the absorbed input and output permutes — 240 on the Wan2.2
  online presets) and `rmsNormRope`. On the Wan DiTs the 60 RoPE fusions are counted as
  `rmsNormRope`; the pair-form RoPE also fires on Irodori, so its `rope` count is no longer 0.
  - The pair-form RoPE, the per-token adaLN and the gated residual each run in one or two
    dispatches instead of three to eight.
  - An a8 linear quantizes its gelu input directly (the gelu output is never stored; also anima's
    a8 presets), the fused attention reads q / k / v token-major when attention runs in a8 (no
    permute copies; Vᵀ from one tiled transpose), and rms_norm → pair RoPE runs as one kernel. One
    33-frame Wan2.2 DiT forward of the default preset takes 2,825 ms of GPU time instead of
    2,927 ms on an RTX 3080 Ti (2,043 → 1,772 dispatches; measured 2026-10-25). `EstimateOptions` takes
    `linearCompute` so the estimate sees the folded gelu.
  - On the online attention route (`attentionCompute: "a8"` × `attentionScoreStorage: "none"`,
    where the shape and device admit the online kernel) the fused attention also absorbs the
    permute after it and stores O token-major itself: one dispatch fewer per attention. The Wan2.2
    DiT on its default preset saves about 15 ms of GPU time per 33-frame forward and 44–49 ms
    per 121-frame forward; its slot backing does not grow.
- Intermediate buffers are packed by least region growth instead of first-fit (ADR 0093 addendum of
  2026-10-26): each slot goes to the region it grows least, and the placement is tried in two orders
  and the smaller kept. The slot backing and `workspaceBytes` shrink — 30.26 → 24.18 GiB summed over
  the default presets of the shipped models, none of them larger (a heuristic: a graph can still pack
  a few bytes worse than first-fit did); the Wan2.2 DiT 880.3 → 717.8 MiB at 33 frames and 3,016.7 →
  2,457.2 MiB at 121 — and a plan holds more, smaller region buffers (up to 33). Outputs are
  unchanged, and planning is faster than before on the largest graphs.
- The kernel fingerprint of a geometry profile (`provenance.kernels`, `@karume/runtime/tune`) hashes
  each kernel's WGSL without its comments and whitespace, so a comment edit in a kernel no longer
  invalidates saved tables. Tables saved by earlier versions mismatch once on the fingerprint and
  need one re-sweep (see **Breaking**); the embedded tables carry the new value.
- `GpuContext.beginBatch` on a device acquired with `gpuTiming: true` no longer throws: the batch runs
  untimed, and runs before and after it keep their per-kernel breakdown (ADR 0021 addendum of
  2026-10-24). The Wan pipelines accept such a device; their VAE decoder (batches) reports no timing.

### Removed

- The Deno command-line examples (`examples/*`, `deno task demo:*`) and the Deno measurement tools
  under `tools/` (`gpu-lab`, `geometry-sweep`, `flag-bench`, `wan-seams`, `anima-residency`,
  `birefnet-ab` and the others) are no longer in the repository (ADR 0127 decision 5); they are to be
  rebuilt as browser applications. The `v0.14.0` tag keeps them.

### Fixed

- gemma4 / gemma4-qat (`@karume/models`): the PLE row cache stopped admitting rows after the
  first prompt with 32 or more distinct token ids, which makes a PLE block resident; decode then
  re-read every row that was not in a resident block. Rows that come from a resident block are now
  kept as copies, and the row cache no longer competes with the resident blocks for the budget
  (what `maxResidentPleBytes` bounds now is under **Breaking**; ADR 0085 addendum of 2026-10-27).
  Outputs are bit-identical. On an RTX 3080 Ti under Node with a local mirror, warm decode after such
  a prompt takes about 6.8 ms per token instead of 32.5–43.2 ms; prompts with fewer distinct ids are
  unaffected.
- `Session.run` lets the device return released memory before it builds a slot backing (the second
  run of a signature, `@karume/runtime`): it submits an empty command list and waits for it, so the
  buffers destroyed by earlier runs are returned before the new backing is allocated. The wait runs
  on every runtime (browsers and Deno included), once per built backing; other runs keep a single
  fence. It matters on implementations that return a destroyed buffer's memory only when a later
  submit completes, as Dawn does: there the previous run's buffers and the new backing were held at
  once, and Wan2.2 at 1280×704×121 ran out of memory on 12 GiB under Node + Dawn; it now completes.
- `@karume/hub/node`: an aborted `nodeDirectory` read rejects with the caller's abort reason, as
  `@karume/hub/deno` does, instead of Node's own `AbortError`. On Node the Hugging Face source
  reads cached files as a stream, as on Deno, instead of loading each body into memory whole.
- `deriveGeometryProfile` (`@karume/runtime/tune`): a reason that compares two ratios prints them
  with enough digits to tell them apart, so a value just below the threshold no longer reads
  `×1.050 < ×1.050`. Which geometries are adopted is unchanged.

### Breaking

- All packages and the exporter: every message the packages print — errors, warnings, diagnostics,
  labels and the notes in generated WGSL headers — is English (ADR 0130). Code that matched the
  Japanese wording of an error message must be re-keyed; the error classes and the structure of
  each message are unchanged. The same holds for the PyPI package `karume` (the exporter): its
  messages, CLI help and docstrings are English; the labels of `UnsupportedAtenOpsError` read
  `[Core ATen]` / `[outside Core ATen]` / `[outside aten]`.
- `@karume/runtime`: a custom `BlockSource.read` (the source behind
  `openContainer({ kind: "source" })`) and a `MemoryPiece.read` of `openMemoryContainer` MUST accept
  concurrent calls and MUST NOT reuse or overwrite a buffer they returned earlier (ADR 0108 addendum
  14). One Session build keeps up to 3 reads in flight and up to 4 returned buffers in use at once:
  the block being uploaded and the scale block that rides with it, plus 2 blocks read ahead (a
  `MemoryPiece.read` sees at most 3 in use, since the container holds the scales itself). A source
  that reads into reused buffers has to copy out of them. A pool that recycled them instead would
  need at least 4 buffers handed out in call order — a buffer written again no earlier than by the
  4th call after the one that returned it (3 for `MemoryPiece.read`) — plus whatever the source
  holds for itself besides, and that size follows the current read-ahead depth, which the contract
  above does not fix. Host RAM during the build now includes up to 2 blocks read ahead besides the
  block being uploaded (at most 2 × 32 MiB more for a `krm` on a local or seek-type source; on the
  hub's scan-type path up to 3 parts near a part boundary — `docs/limitations.md`).
- `@karume/runtime`: `GeometryProfile` gains the required field `i8a8.conv3d`, the tile geometry of
  conv3d on int8 activations (ADR 0115 addendum decision 11). A stored or hand-written profile
  without it is rejected by `acquireGpu({ geometryProfile })`'s validation and by
  `parseGeometryProfileJson` (which names the field): re-derive the table from a new sweep, or add
  the field (`DEFAULT_GEOMETRY_PROFILE.i8a8.conv3d` is the geometry conv3d ran before). The new
  sweep cases move the case-set version (`provenance.caseSet`), and the kernel fingerprint
  (`provenance.kernels`) is computed without WGSL comments (see **Changed**), so every saved table
  mismatches once (`geometryProfileMismatch`) and needs one re-sweep. `GeometrySweepOp`
  (`@karume/runtime/tune`) gains `"i8a8-conv3d"`.
- `@karume/hub`: `loadManifest` and `clearHubCache` no longer delete the cache namespaces that hub
  0.6 and earlier wrote (`karume/1` and the `karume/1:*` names), and `loadManifest` no longer
  lists `CacheStorage` on entry; the migration period from those versions ends here (ADR 0080
  addendum of 2026-10-28). A cache they left behind stays until it is reclaimed by hand:
  `caches.delete("karume/1")`, plus every name from `caches.keys()` that starts with `karume/1:`.
- `@karume/models`: public names lose their family prefix (ADR 0136). Each subpath exports bare
  names: drop the prefix and keep the rest, re-casing its first letter after a lowercase prefix
  (`Sbv2Pipeline` → `Pipeline`, `ANIMA_SOURCES` → `SOURCES`, `Sbv2GenerateOptions` →
  `GenerateOptions`, `WanTi2vPipeline` → `Ti2vPipeline`, `wanFrameToRgba` → `frameToRgba`). Five
  names change beyond that: `toSbv2Utterance` → `toUtterance`, `parseGemma4PipelineConfig` →
  `parsePipelineConfig`, `animaLatents` → `latentStats`, and umT5's `Umt5EncoderAssets` /
  `Umt5EncoderFromPretrainedOptions` → `Assets` / `FromPretrainedOptions`. Names that had no prefix
  keep their spelling (`GeneratedImage`, `DepthMap`, `AlphaMatte`, `LabSegment`, the `Generation*`
  vocabulary, …), but like every family name they leave the flat barrel: a barrel import of
  `formatResolution` or `GenerationCapacityError` becomes `anima.formatResolution` /
  `gemma.GenerationCapacityError`, or an import from the subpath. The barrel (`@karume/models`)
  no longer exports family names flat: it exports the shared surface (`FromPretrainedHubOptions`,
  `FromPretrainedComponentOptions`, `ComponentSource`, `ModelInputError`, `KARUME_SOURCES`,
  `encodePng`, `normalizeToNchw`, `resizeRgb8`, `Rgb8Image`, `decodeWav`, `encodeWav`, `DecodedWav`)
  and one namespace per family, named after the subpath in camelCase — `anima`, `birefnet`,
  `depthAnything`, `gemma`, `gemma4Qat`, `irodori`, `sbv2`, `siglip2`, `umt5`, `vowelDetector`,
  `wan`. A namespace is the subpath module itself, types included (`sbv2.Pipeline`,
  `sbv2.SOURCES`, `sbv2.Utterance`). Code that uses one family imports the bare names from its
  subpath (`import { Pipeline, SOURCES, toUtterance } from "@karume/models/sbv2"`); code that uses
  several imports namespaces (`import { anima, sbv2 } from "@karume/models"`, or
  `import * as sbv2 from "@karume/models/sbv2"`). `Sbv2InputError` is now `InputError`
  (`sbv2.InputError`), and its runtime `name` changes from `"Sbv2InputError"` to
  `"sbv2.InputError"`: re-key code that branches on `err.name` (`instanceof ModelInputError` is
  unaffected). Messages name the public class the same way (`"sbv2.Pipeline: …"`,
  `"wan.Ti2vPipeline: …"`), and the hint for an omitted ref reads
  `SOURCES["sbv2-jvnv"] (@karume/models/sbv2)`. The full list of renamed names (0.14 → 0.15; on the
  subpaths, names not listed keep their spelling):
  - `./anima`: `AnimaPipeline` → `Pipeline`, `AnimaAssets` → `Assets`, `AnimaFromPretrainedOptions`
    → `FromPretrainedOptions`, `AnimaGenerateEvent` → `GenerateEvent`, `AnimaGenerateRequest` →
    `GenerateRequest`, `AnimaLatentSnapshot` → `LatentSnapshot`, `AnimaPipelineOptions` →
    `PipelineOptions`, `AnimaRunComponent` → `RunComponent`, `AnimaSamplerType` → `SamplerType`,
    `ANIMA_SAMPLER_TYPES` → `SAMPLER_TYPES`, `AnimaResidency` → `Residency`, `AnimaResidencyAction`
    → `ResidencyAction`, `AnimaResidencyReason` → `ResidencyReason`, `ANIMA_SOURCES` → `SOURCES`,
    `animaLatents` → `latentStats`.
  - `./birefnet`: `BirefnetPipeline` → `Pipeline`, `BIREFNET_SOURCES` → `SOURCES`, `BirefnetAssets`
    → `Assets`, `BirefnetFromPretrainedOptions` → `FromPretrainedOptions`, `BirefnetPipelineOptions`
    → `PipelineOptions`.
  - `./depth-anything`: `DepthAnythingPipeline` → `Pipeline`, `DepthAnythingAssets` → `Assets`,
    `DepthAnythingFromPretrainedOptions` → `FromPretrainedOptions`, `DepthAnythingPipelineOptions` →
    `PipelineOptions`, `DEPTH_ANYTHING_SOURCES` → `SOURCES`.
  - `./gemma`: `Gemma4Pipeline` → `Pipeline`, `GEMMA4_CHUNK_BUCKETS` → `CHUNK_BUCKETS`,
    `Gemma4Assets` → `Assets`, `Gemma4ChatOptions` → `ChatOptions`, `Gemma4EstimateOptions` →
    `EstimateOptions`, `Gemma4FromPretrainedOptions` → `FromPretrainedOptions`,
    `Gemma4PipelineOptions` → `PipelineOptions`, `Gemma4SequenceOptions` → `SequenceOptions`,
    `Gemma4ChatStop` → `ChatStop`, `Gemma4ChatStream` → `ChatStream`, `Gemma4PrefillProgress` →
    `PrefillProgress`, `Gemma4RunPhase` → `RunPhase`, `Gemma4PleResidency` → `PleResidency`,
    `Gemma4ChatSession` → `ChatSession`, `Gemma4ChatOverflow` → `ChatOverflow`,
    `Gemma4ChatOverflowPolicy` → `ChatOverflowPolicy`, `Gemma4ChatSessionHost` → `ChatSessionHost`,
    `Gemma4ChatSessionOptions` → `ChatSessionOptions`, `Gemma4ChatTurnOptions` → `ChatTurnOptions`,
    `Gemma4DefaultSampler` → `DefaultSampler`, `Gemma4PipelineConfig` → `PipelineConfig`,
    `GEMMA4_SOURCES` → `SOURCES`, `parseGemma4PipelineConfig` → `parsePipelineConfig`,
    `Gemma4RopeLayerSpec` → `RopeLayerSpec`, `Gemma4RopeLayerType` → `RopeLayerType`,
    `Gemma4RopeSpec` → `RopeSpec`, `gemma4RopeInputs` → `ropeInputs`, `gemma4ChatPrompt` →
    `chatPrompt`, `gemma4ChatTurn` → `chatTurn`, `Gemma4ChatMessage` → `ChatMessage`,
    `Gemma4ChatRole` → `ChatRole`, `GemmaDecodeOptions` → `DecodeOptions`, `GemmaTokenizer` →
    `Tokenizer`.
  - `./gemma4-qat`: `Gemma4QatPipeline` → `Pipeline`, `Gemma4QatFromPretrainedOptions` →
    `FromPretrainedOptions`, `Gemma4QatPipelineOptions` → `PipelineOptions`, `gemma4QatRopeInputs` →
    `ropeInputs`; the Gemma names it re-exports as under `./gemma`.
  - `./irodori`: `IrodoriPipeline` → `Pipeline`, `IrodoriAssets` → `Assets`,
    `IrodoriFromPretrainedOptions` → `FromPretrainedOptions`, `IrodoriGeneratedAudio` →
    `GeneratedAudio`, `IrodoriGenerateEvent` → `GenerateEvent`, `IrodoriGenerateRequest` →
    `GenerateRequest`, `IrodoriLatentSnapshot` → `LatentSnapshot`, `IrodoriPipelineOptions` →
    `PipelineOptions`, `IrodoriRunComponent` → `RunComponent`, `IrodoriSpeakerInput` →
    `SpeakerInput`, `IRODORI_SOURCES` → `SOURCES`.
  - `./sbv2`: `Sbv2Pipeline` → `Pipeline`, `Sbv2Assets` → `Assets`, `Sbv2FromPretrainedOptions` →
    `FromPretrainedOptions`, `Sbv2GenerateOptions` → `GenerateOptions`, `Sbv2PipelineOptions` →
    `PipelineOptions`, `Sbv2RunComponent` → `RunComponent`, `toSbv2Utterance` → `toUtterance`,
    `Sbv2Mora` → `Mora`, `Sbv2Phrases` → `Phrases`, `Sbv2Utterance` → `Utterance`, `Sbv2Word` →
    `Word`, `Sbv2InputError` → `InputError`, `SBV2_SOURCES` → `SOURCES`.
  - `./siglip2`: `Siglip2Pipeline` → `Pipeline`, `Siglip2Assets` → `Assets`,
    `Siglip2FromPretrainedOptions` → `FromPretrainedOptions`, `Siglip2PipelineOptions` →
    `PipelineOptions`, `SIGLIP2_SOURCES` → `SOURCES`.
  - `./umt5`: `Umt5Encoder` → `Encoder`, `Umt5EncodeOptions` → `EncodeOptions`, `Umt5EncoderAssets`
    → `Assets`, `Umt5EncoderFromPretrainedOptions` → `FromPretrainedOptions`, `Umt5EncoderOptions` →
    `EncoderOptions`, `Umt5Encoding` → `Encoding`, `UMT5_SOURCES` → `SOURCES`.
  - `./vowel-detector`: `VowelDetectorPipeline` → `Pipeline`, `VowelDetectorAssets` → `Assets`,
    `VowelDetectorFromPretrainedOptions` → `FromPretrainedOptions`, `VowelDetectorPipelineOptions` →
    `PipelineOptions`, `VowelDetectorResult` → `Result`.
  - `./wan`: `WanPipeline` → `Pipeline`, `WanTi2vPipeline` → `Ti2vPipeline`,
    `WanTi2vGenerateRequest` → `Ti2vGenerateRequest`, `WAN_SOURCES` → `SOURCES`, `WanI2vFit` →
    `I2vFit`, `WanAssets` → `Assets`, `WanFromPretrainedOptions` → `FromPretrainedOptions`,
    `WanGenerateEvent` → `GenerateEvent`, `WanGenerateRequest` → `GenerateRequest`,
    `WanLatentSnapshot` → `LatentSnapshot`, `WanPipelineOptions` → `PipelineOptions`,
    `WanRunComponent` → `RunComponent`, `WanPrompt` → `Prompt`, `WanPromptRole` → `PromptRole`,
    `wanFrameToRgba` → `frameToRgba`.
- `@karume/models`: `maxResidentPleBytes` (gemma4 / gemma4-qat) now bounds the resident whole PLE
  blocks only. The row cache (at most 256 rows — 2,329,600 B for regular E2B, 1,182,720 B for QAT
  E2B) sits outside it as headroom, so the host RAM PLE holds is at most that budget plus the row
  cache; a budget of 0 still keeps nothing, rows included (ADR 0085 addendum of 2026-10-27).
- `karume-irodori-v4.1-small` (republished with this release) no longer stores the 26 roles (90
  files, 5,637 MiB) that are byte-identical to `karume-irodori-v4-small`: its manifest references
  them in that repository at its pinned revision (ADR 0038 §7 addendum of 2026-10-28). The hub
  follows the references; a local directory source of v4.1-small (`nodeDirectory` /
  `denoDirectory`) now needs `crossRepo` to map `hdae/karume-irodori-v4-small` to a v4-small
  mirror, since an unmapped reference fails loudly. `karume-irodori-v4-small` is unchanged.
- exporter (`karume dist`): the five cross-repository reference options `--ref-repo` /
  `--ref-revision SHA` / `--ref-dist` / `--ref-model` / `--ref-role` are removed (ADR 0038 §7
  addendum of 2026-10-28). Which roles a model borrows from which repository is now the pipeline's
  declaration (`Pipeline.references` — per model, a tuple of `CrossRepoReference(repo_name, model,
  roles)`), and a build supplies only the commit: `--ref-revision NAME=SHA`, once per referenced
  repository (NAME = the repository name without the owner). The caller of `karume.dist.main`
  passes where the referenced distributions are (`referenced_dist`) and may confirm the borrowed
  files before anything is written (`check_references`); `assemble_family(external=…)` takes a
  sequence of `ExternalComponents`, so one build can reference several repositories (a single
  `ExternalComponents` is no longer accepted — wrap it in a tuple), and
  `resolve_external_components` (which turned the five options into one `ExternalComponents`) is
  removed. A declared reference without a revision, a revision for a repository the build does not
  reference, a reference to the repository being built, and an output location that is a
  referenced distribution fail before anything is written.
  The repository's distribution driver (`tools/export-recipes/dist.py`, outside the wheel) can
  supply the revisions with `--resolve-refs hf` instead, which reads each referenced repository's
  main from the Hugging Face API and requires every borrowed file to be in that commit with the
  local bytes before anything is written.

## [0.14.0] - 2026-10-16

### Added

- Conversation forking. `GenerationContext.fork()` (`@karume/runtime`) returns an independent
  context with the same capacity that holds a copy of every state slot and the logical length;
  `GenerationSequence.fork()` and `Gemma4ChatSession.fork()` (`@karume/models`) build on it and
  also carry over the pending frontier token, the speculation gate's observations and, for the
  chat session, the history (a session whose KV cache is empty copies only the history and makes
  no GPU copy). Each branch is owned and disposed by the caller and does not depend on the
  original. Regenerating a reply is written as "keep the base session, fork it each time and
  `send` on the branch"; there is no separate `regenerate`. The same seed gives the same reply: the
  sampler's random stream is rebuilt from its `seed` (default 0) on every generate and the copied
  KV cache is bit-identical, so vary the seed per attempt (for example
  `send(text, { sampler: { ...spec, seed: attempt } })`) with a temperature above 0 (a temperature of
  0 is greedy and ignores the seed). Every branch adds one context's state
  bytes of VRAM. `fork()` is rejected while a run (including a drafter's run that reads the KV
  cache), a batch reservation or a deferred commit is pending, on a borrowing context, and after
  dispose; the sequence and chat-session versions throw synchronously when already disposed (the
  chat session also while a turn is running). Token sequences after a fork match the unforked
  sequence of operations without speculation and with `speculative: "always"`; with the
  self-tuning gate they match on devices where the speculation equality check passes.
- `SessionDiagnostics.lastRunPipelines`: per-pipeline-key dispatch counts of the last run as
  planned, filled with or without `gpuTiming` and on the resident path (`enqueue`) too; the key
  spelling is a diagnostic label outside semver.
- `AnimaPipelineOptions` accepts `linearCompute`, `attentionCompute` and `attentionScoreStorage`, and
  `IrodoriPipelineOptions` accepts `linearCompute`; in both families they apply to the DiT
  session only (text encoders and the VAE keep the quant declaration). An explicit value wins over
  the quant's `session` declaration, which wins over the runtime default; invalid values and
  combinations the runtime rejects throw `ModelInputError` before any weight bytes are fetched, and
  an `"f16"` choice adds `shader-f16` to the GPU requirements.
- `sessionOptionsViolation(options)` (`@karume/runtime`): the GPU-independent acceptance check of
  `SessionOptions` (types, spellings, combinations, ranges) that session construction applies,
  returned as a message so callers can reject options before loading weights.
- `fitsHeadroom(gpu, bytes)` (`@karume/runtime`): reports whether `bytes` can be allocated on the
  device right now. It makes a trial `createBuffer` allocation (the one out-of-memory path WebGPU
  guarantees not to lose the device), destroys it and waits for the release before answering
  `true` or `false`. The answer is a point-in-time fact, not a reservation; validation errors and
  device loss are thrown.
- `@karume/runtime/tune`: a second entry point of `@karume/runtime` for tuning the GEMM tile
  geometry inside an application. `runGeometrySweep(options)` acquires a dedicated GPU device, sweeps
  the candidate geometries (`quick`, `quick+` or `full`, optionally narrowed by op or case, with
  progress callbacks and an `AbortSignal`) and returns the sweep record
  (`karume-geometry-sweep/2`); `deriveGeometryProfile(reports, options)` derives a `GeometryProfile`
  and the per-field verdicts from one or more records with the same rules as the repository's
  profile generator; `geometryProfileJson(profile)` serializes a profile (`Infinity` as `1e999`) for
  storage and `acquireGpu({ geometryProfile })`. `deriveGeometryProfile` also accepts sweeps
  measured with Chrome's 100 µs-rounded timestamps (no developer flag): instead of rejecting them,
  it bounds the rounding error of every observation and drops from the ratio material only those
  whose bound exceeds 1% (they are listed in the verdicts); wall-clock-only sweeps are still
  rejected. The main entry (`@karume/runtime`) is unchanged.
- `@karume/runtime/tune` can tell whether a stored profile may still be used.
  `parseGeometryProfileJson(text)` reads the text of `geometryProfileJson` back into a
  `GeometryProfile`; it rejects unknown fields at every level, a last `maxRows` that lost its
  `Infinity` (plain `JSON.stringify` writes `null`), and anything the injection check rejects, with
  a `GeometryProfileParseError` that names the field. `geometryProfileMismatch(profile, adapterInfo)`
  returns `undefined` when the profile matches, otherwise the first mismatch as a message: the four
  adapter fields the profile was swept on (`vendor`, `architecture`, `device`, `description`, empty
  strings included), the kernel fingerprint (a hash of the pipeline keys, params, WGSL and
  workgroup counts that the profile and the default geometry give for the sweep's shapes, which the
  function derives again from the profile without a GPU) and the case-set id (`sweepCaseSetId()`,
  a hash of the sweep's cases and `gemmRows` bounds that leaves out the cases' descriptions). A
  profile derived from sweeps carries these in `GeometryProfile.provenance` (`candidateSet`,
  `adapter` as the four fields, `kernels` and `caseSet`, next to `sweep`, `sha256` and `date`), and
  `deriveGeometryProfile` requires all its records to agree on the four adapter fields. A runtime
  update that changes those kernels or the sweep's cases makes stored profiles mismatch: sweep
  again. Injection (`acquireGpu({ geometryProfile })`) still ignores `provenance`.
- The sweep record (`karume-geometry-sweep/2`, unchanged format) gains `startedAt`, `aborted`,
  `cases[].elapsedMs`, `caseSet` (the case-set id) and `defaultKernels` (the kernel fingerprint of
  the default profile). `deriveGeometryProfile` refuses a record whose `caseSet` or
  `defaultKernels` differs from the current runtime's; records without these fields are accepted
  as before. A derived profile's `provenance.userAgent` lists the records' `userAgent` values as an
  array of strings, distinct and in order of appearance (`{ deno }` becomes `Deno/<version>`; it is
  left out when any record lacks `userAgent`); it is informational and not part of
  `geometryProfileMismatch`.
- The sweep record also gains `candidateKernels`, a fingerprint of the kernels behind its measured
  rows (every row without `error`, rebuilt from its case, geometry and the record's `dp4a`).
  `deriveGeometryProfile` derives it again from the record's rows and refuses the record when it
  differs, so a runtime that changed only the candidate kernels (not the default ones that
  `defaultKernels` covers) no longer builds a profile from outdated speedups and output matches;
  records without the field are accepted as before.

- Same-machine A/B gates for the practical quant seats of anima (default seat), irodori `i8-a8` and
  sbv2 `i8-a8` (ADR 0110 decision 5): the reference seat is derived from the manifest (same weights,
  empty `session`), the observation point is where the seat first takes effect (step-1 latent / sbv2
  front outputs), and the gate checks determinism, census and a declared relRMS band. `results.json`
  gains the optional `comparisons` field (schema unchanged) and `tools/verify-diff` renders it.
- BiRefNet recipe: an `f16` weight series (`python -m birefnet.export --dtype f16`, exclusive with
  `--verify`) and quant seats derived from each upstream checkpoint's storage type (ADR 0113): no
  seat is wider than the checkpoint, and the default is the seat of the same width. The `lucida`
  distribution gains an `f16` seat next to `f32`, which stays the default; Lucida is stored in
  f32, so its `f16` seat is quantized. The `birefnet` (BiRefNet_HR) distribution carries `f16`
  only (see Breaking): the upstream checkpoint is itself stored in f16, so that seat is lossless.
  The NOTICE and model card say which seat is lossless, and the card's GPU memory figures are
  measured per checkpoint on the seat they name. For BiRefNet_HR the export now writes the `f16`
  series by default and refuses `--dtype f32`. Each compressed series records its export-time
  quantization error against the unrounded f32 outputs in `quality.json`, and the export refuses to
  publish an `f16` series of an all-f16 checkpoint unless every case is bit-identical, or a lossy one
  whose worst alpha MAE reaches half an 8-bit alpha step (a provisional line). At 1024² the
  BiRefNet_HR resident weights drop from 919 MiB (`f32`) to 509 MiB (`f16`), and to 431 MiB with the
  window-mask change under Changed. This release republishes both repositories with these seats
  (pinned in `BIREFNET_SOURCES`).
- `tools/flag-bench`: a Deno benchmark that compares Gemma execution flags against a reference on the
  same machine (GPU time as the primary metric, wall clock secondary) and records which kernel keys
  actually ran.
- Device-keyed sha256 reference rows for six more test suites: the SigLIP 2 and Gemma 4 golden
  tests (f32 safetensors of the pooled output / the last-position logits row), the BiRefNet and
  Depth Anything real-image tests and the vowel-detector end-to-end chain (f32 safetensors of the
  raw output), and one row per Gemma 4 / Gemma 4 QAT quant seat, enumerated from the mirror's
  manifest (the token ids of a fixed 64-token greedy prompt). Runtime-side fixtures live in
  `packages/runtime/tests/fixtures/references/`. Where a row is an extra check on an existing
  test, it is created and compared only after that check passes, and a case without a row for the
  current environment still records its measured sha256 in `results.json`.
- `AnimaPipelineOptions.residency` and `AnimaGenerateRequest.residency` (`"per-stage"` | `"transformer"`,
  default `"per-stage"`, ADR 0112): `"transformer"` keeps the DiT session alive after a `generate`, so
  the next `generate` on the same pipeline skips reloading the DiT weights, re-deriving its plan and
  rebuilding its intermediate buffers (about 2.45 s, or 10.4% of the wall time, per image from the
  second call onward, measured on an Intel Arc B570 at 1024² with the default quant). The request
  value decides whether the DiT is kept after that call; a DiT that is already resident is always reused. Keeping it raises peak VRAM, because the
  text and VAE stages load on top of it (about +2.6 GiB at 1024² with the default quant). While a
  DiT is resident, the pipeline checks with a trial allocation (`fitsHeadroom`), before the text
  stages and again before the VAE stage, whether the next stage fits on top of it; if it does not,
  the pipeline drops the resident DiT before building that stage (reason `headroom`) and stays
  per-stage for the rest of its life. The check runs up front because on Deno an out-of-memory
  error raised while uploading weights can already have lost the device. As a second line, when
  another stage, or a DiT carried over from an earlier call, still runs out of memory (as a
  `GpuOutOfMemoryError`), the pipeline drops the resident DiT, waits for the release to reach the
  device, retries that stage once, and likewise stays per-stage. A DiT built in the
  same call that runs out of memory is not evicted; the error is thrown as on the per-stage path.
  A failed call with `"per-stage"` still releases a carried-over DiT. Unknown values throw
  `ModelInputError` before any weight bytes are fetched. The
  new `residency` event reports each change (`retained` / `released` / `evicted`, with the reason);
  the `AnimaResidency`, `AnimaResidencyAction` and `AnimaResidencyReason` types are exported from
  `@karume/models` and `@karume/models/anima`.
- `SessionDiagnostics.geometryProfile`: the id of the tile-geometry profile the session selected
  (`"default"` on adapters without a profile). The name is a diagnostic label outside semver.
- `BUILTIN_GEOMETRY_PROFILES` (`@karume/runtime`): the built-in tile-geometry profiles as values, so an
  application can pick one by id and inject it with `acquireGpu({ geometryProfile })` — for
  example `apple-metal-3` on an Apple M2 that Chrome reports without a description.
- `acquireGpu({ geometryProfile })`: inject one static tile-geometry profile for the device (ADR
  0115), for adapters without a built-in profile — typically the table `tools/geometry-sweep`
  generates from a sweep on that machine. When given, the adapter's vendor and architecture are
  not consulted, every session on the device and the dp4a canary use the table, and nothing is
  measured at run time. A malformed table throws `GpuFeatureError` before any device is created,
  including a value with missing or mistyped fields (for example one read from storage without
  `parseGeometryProfileJson`), and so does a table with a geometry that exceeds the adapter's
  workgroup limits (`maxComputeInvocationsPerWorkgroup`, `maxComputeWorkgroupSizeX` / `Y`,
  `maxComputeWorkgroupStorageSize`); the message names the field, the geometry and the limit.
  `geometryProfile` also accepts a synchronous callback `(adapterInfo) => GeometryProfile |
  undefined`, called once per `acquireGpu` after the adapter is obtained and before the device is
  created, with the same adapter information that becomes `GpuContext.adapterInfo`: a returned
  table goes through the same check, `undefined` means automatic selection, and an exception thrown
  by the callback propagates without creating a device. A callback that returns a Promise is
  rejected with `GpuFeatureError` (load stored tables before calling `acquireGpu`). The runtime
  does not compare the returned table with the adapter; call `geometryProfileMismatch` inside the
  callback for that. The adapter information handed to the callback (and `GpuContext.adapterInfo`)
  is frozen, including the empty-valued record used when the adapter has no `info`. The types
  `GeometryProfile`, `GemmRowsRule`, `GemmGeometry` and `I8a8Geometry` are exported for it; the
  built-in profiles are available only as the frozen values in `BUILTIN_GEOMETRY_PROFILES`.
- IR op `conv3d` (ADR 0118): an **unbatched** 3-D convolution
  `x[Cin,T,H,W] * W[Cout,Cin/groups,Kt,Kh,Kw] + b[Cout] → [Cout,Tout,Hout,Wout]` with `stride` /
  `padding` / `dilation` as `[T, H, W]` triples and a scalar `groups`, all four mandatory. The
  runtime runs it on the GPU as an implicit GEMM with `groups == 1` and f32 / f16 / i8 weight
  storage; a graph with `groups > 1` is rejected when the session is built. The exporter keeps
  `aten.conv3d` as one node for an unbatched input (normalizing scalar spatial arguments to
  triples and synthesizing a zero bias when there is none) and fails loudly on a batched rank-5
  input.
- `ChunkBudgetStats.submitGpuTime` (`SessionDiagnostics.submit.chunkBudget`): on a device with
  `gpuTiming`, the GPU-side span of every submit is measured from its own timestamps, and the
  session keeps the count, the largest span, the same two for the submits made before the
  adaptive budget had a measurement, and the heaviest single dispatch with its pipeline key. It
  adds no wait and is undefined without `gpuTiming`; values are in timestamp units like
  `GpuTimingEntry.ns`.
- `@karume/models/wan` (also in the barrel): Wan2.1 T2V 1.3B text-to-video (ADR 0118).
  `WanPipeline.fromPretrained(source, { model?, quant?, gpu?, onRunDiagnostics?, … })` loads a
  `karume/5` distribution with pipeline `wan/1` (the `karume-wan2.1` layout: model `t2v-1.3b`,
  the transformer and the two VAE chunk-graph containers `vae_decoder_first` /
  `vae_decoder_next`, and the precomputed text-embedding asset `text_embeds`). `karume-wan2.1` is
  not published on Hugging Face (`WAN_SOURCES` has no Wan2.1 key), so a local copy is passed as a
  directory source handle. `WanPipeline.fromAssets({ manifest, assets })` builds the same
  pipeline from bytes already held. The manifest's `pipelineConfig` declares the defaults for
  `steps`, `guidance` and `shift`, and a quant `session` key other than `linearCompute`,
  `attentionCompute` and `attentionScoreStorage` is rejected before weights are fetched.
  `WanRunComponent` is `text_encoder`, `transformer`, `vae_decoder_first` / `vae_decoder_next`
  and, for Wan2.2 image-to-video only, `vae_encoder_pre` / `vae_encoder_attn` /
  `vae_encoder_post` (the `stage` event's `component` `vae_encoder`; Wan2.1 never emits them).
  `generate({ prompt, negativePrompt?, seed | latents, steps?, guidance?,
  shift?, frames = 33, width = 832, height = 480, onEvent? })` returns `GeneratedVideo`
  (`[3, F, H, W]` f32 in `[-1, 1]`, and `fps` — 16 for Wan2.1, a fact of the upstream model rather
  than a knob): the DiT runs with classifier-free guidance as two batch-1 passes, the flow-matching
  UniPC scheduler runs on the host, and the VAE always decodes in tiles.
  `prompt` and `negativePrompt` must be one of the prompts stored in the embedding asset (original
  or normalized text — `WanPipeline.prompts` lists them); any other string, a size other than
  832×480 / 480×832, a frame count other than 4n+1 in 5–81, and out-of-range knobs throw
  `ModelInputError` before any weight reaches the GPU. A GPU with `gpuTiming` is rejected at construction (the VAE stage needs
  batches). `wanFrameToRgba(video, frame)` converts one frame to 8-bit RGBA for `encodePng`
  (it reads only `frames`, `width`, `height` and `data`, so a video assembled by hand needs no
  `fps`).
- Exporter recipes: `dist.py --pipeline wan` assembles the Wan2.1 series into the
  `karume-wan2.1` distribution (Apache-2.0 `LICENSE.md` and the change `NOTICE.md` at the root, a
  model card listing the pinned upstream revision and the fixed prompts). It refuses series whose
  storage does not match their role (f16 for the VAE and the f16 transformer, i8 for the int8
  transformer and the text encoder), whose container provenance names another upstream revision or license, a
  transformer without its RoPE base tables, and an embedding asset made from another revision, with
  other prompts or with a width that does not match the transformer.
- Wan2.1 int8 transformer quants (ADR 0120): `wan.export_dit --dtype i8` writes the
  `wan2.1-t2v-1.3b-i8-dyn` series (the 307 linear weights as per-output-channel int8; bias, norm and
  modulation tables stay f32), and `dist.py --pipeline wan` adds two quants to `karume-wan2.1`:
  `f16+dit8` (int8 transformer weights, f32 compute — the reference quant) and
  `f16+dit8-a8-attn8-s16` (int8 weights with per-token int8 activations in linear and attention,
  f16 score storage). `f16+dit8-a8-attn8-s16` is the default, so `WanPipeline` without `quant`
  runs it; pass `quant: "f16"` for the f16 transformer. On an Intel Arc B570 a 50-step, 33-frame
  clip took 952 s instead of about 30 minutes with `f16`, and an 81-frame clip 3,703 s instead of
  about 2 hours. `WanPipeline` accepts `linearCompute`, `attentionCompute` and
  `attentionScoreStorage` from the quant declaration.
- `karume-umt5-xxl` (ADR 0119 / 0122): a distribution of the umT5-XXL text encoder alone (`dist.py --pipeline umt5`,
  pipeline `umt5-encoder/1`, quant `i8`, 26 parts) with the tokenizer of `google/umt5-xxl` as the asset
  `tokenizer` (format `karume-umt5-tokenizer/1`, no prompt cleaning). It is published as
  `hdae/karume-umt5-xxl` and pinned in `UMT5_SOURCES["umt5-xxl"]`. The containers name the original
  `google/umt5-xxl` commit as their upstream (the Wan2.1 checkpoint's `text_encoder` holds
  bit-identical float32 encoder weights, ADR 0122), and the exporter series is `umt5-xxl-i8-dyn`;
  `wan.umt5_export` selects the umT5 upstream with `--upstream` and the Wan text snapshot with
  `--model`, and rejects an option the subcommand does not use. The Wan distributions reference its
  `text_encoder` across repositories and ship their own tokenizer asset `umt5_tokenizer` with Wan's prompt
  cleaning.
- `@karume/models/umt5` (ADR 0122): `Umt5Encoder` runs the umT5-XXL encoder on its own —
  `Umt5Encoder.fromPretrained(ref)` / `fromAssets`, `tokenize(text)`, and `encode(text, { signal })`, which
  returns the token ids and the last hidden states `[L, 4096]` (f32, row-major). The session stays
  resident until `dispose()`. The text is tokenized as is: out-of-vocabulary characters, in-text special
  tokens, `▁` right after a space, whitespace other than U+0020, a trailing space, more than 512 tokens and
  an empty text are rejected with `ModelInputError` (on those inputs `transformers` and `tokenizer.json`
  disagree, or the graph cannot take them).
- `WanPipelineOptions.textEncoder: "gpu" | "precomputed"` (default `"gpu"`): the GPU route runs umT5 and
  accepts any prompt (2–512 tokens; out-of-vocabulary characters, in-text special tokens, HTML entity
  candidates, mojibake, C1 controls and unassigned code points are rejected with a message that says how
  to fix the prompt); `"precomputed"` keeps the fixed-prompt embedding asset and does not fetch umT5.
  A distribution without the umT5 cross-repository reference needs `textEncoder: "precomputed"` (the
  error says so). Every Wan quant declares `requiredLimits` of 1,050,148,864 bytes for
  `maxBufferSize` / `maxStorageBufferBindingSize` (the vocabulary embedding), also on the
  precomputed route. `WanPipelineOptions.signal` and `WanGenerateRequest.signal` cancel loading and generation (the signal's
  reason is thrown as is; the next `generate` works after a cancellation).
- Exporter recipes: third-party umT5-compatible text encoders can be converted for local experiments
  (ADR 0122). `python -m wan.umt5_intake --repo <owner/name> --revision <commit> --file <name>.safetensors
  --name <name>` fetches the weights at a pinned revision, checks their sha256 and records them under
  `inputs/umt5/<name>/` (`intake.json`, format `karume-umt5-intake/2`); `wan.umt5_export --intake` writes
  the `umt5-xxl-<name>-i8-dyn` series (BF16 weights are widened to F32 on read), and `dist.py --pipeline
  umt5 --intake` assembles a local mirror (`umt5-xxl-<name>-local`, default output
  `outputs/misc/local-dist/<name>`; paths under `models/` are refused). Weights whose license is not
  declared are recorded as `NOASSERTION` and need `--allow-undeclared-license`; the mirror then has no
  `LICENSE.md`.
- `WanTi2vPipeline` (`@karume/models/wan`, also in the barrel): Wan2.2 TI2V 5B text-to-video
  (ADR 0121). It has the same surface as `WanPipeline` (`fromPretrained`, `fromAssets`, `prompts`,
  `generate`, `dispose`) and shares its public types (`WanGenerateRequest`, `GeneratedVideo`,
  `WanGenerateEvent`, `WanPipelineOptions`, …); it reads manifests with pipeline `wan-ti2v/1`, and
  each class rejects the other's pipeline. Accepted sizes are 1280×704 and 704×1280 with 4n+1
  frames from 5 to 121 (default 1280×704, 33 frames); the latents are `[48, F', H/16, W/16]` and
  `fps` is 24. 121 frames at 1280×704 have completed on a 12 GiB GPU (RTX 3080 Ti, Deno). On a
  GPU with about 10 GB such as the Intel Arc B570, clips up to 57 frames have been checked; longer
  clips are not supported there, as none of them was run there (a memory estimate puts 81 and 121
  frames beyond that GPU's limit; the other lengths were not estimated).
  Image-to-video: pass `image` (an `Rgb8Image`, now also exported from `./wan`) to
  `WanTi2vPipeline.generate` (`WanTi2vGenerateRequest`); the first latent frame is conditioned on the
  image as in diffusers' `WanImageToVideoPipeline`. Without `width` / `height` the accepted size
  closest to the image's aspect ratio is chosen (landscape on a tie). `fit: "crop"` (the default —
  the official Wan2.2 preprocessing: resize to cover with LANCZOS, bit-exact with Pillow, then a
  center crop) or `fit: "stretch"` (diffusers' direct resize) picks how the image is fitted; with
  only two accepted sizes, more of a square or 4:3 image is cropped than in the official
  pipeline. `WanPipeline` (Wan2.1) rejects `image` and `fit`. The distribution now also carries the
  VAE encoder (three f16 graphs, 108 MB), fetched for text-to-video too. The `karume-wan2.2`
  distribution is published as `hdae/karume-wan2.2` and pinned in `WAN_SOURCES["wan2.2"]`;
  `dist.py --pipeline wan-ti2v` still assembles a local mirror for `fromPretrained`, and
  `fromAssets` builds the pipeline from a manifest and the exported series containers. The
  distribution has two quants, `f16+dit8-a8-attn8-s16` (the default: int8 transformer with int8
  activations) and `f16+dit8` (int8 transformer weights, f32 compute — the reference quant), and no
  `f16` quant; its manifest declares 50 steps, guidance 5.0 and shift 5.0, and like `karume-wan2.1`
  it references the `text_encoder` of `karume-umt5-xxl` across repositories.
  `deno task demo:wan --generation wan2.2` runs it (the default generation stays `wan2.1`), and
  `--image <PNG|JPEG>` with an optional `--fit <crop|stretch>` runs image-to-video; the example
  decodes the file with fast-png and jpeg-js, which are dependencies of the examples only (PNG gives
  Pillow's pixels exactly, JPEG differs slightly). The gpu-lab Wan tab gains a generation choice
  and, for Wan2.2, a condition image decoded by the browser (`createImageBitmap`); its JSON
  records the generation and the condition image of an image-to-video row. Both the example and the gpu-lab tab apply the EXIF orientation of a JPEG or PNG, so a
  phone photo tagged to be shown upright is used upright, and both pick the same "auto" size for
  it. This intentionally differs from the official `generate.py`, which does not apply the
  orientation; an image without an orientation tag gives the same pixels either way.
- Measuring the seams of the Wan transformer loop (the host work, uploads and readbacks between
  the transformer forwards). Each row of the gpu-lab Wan tab gains `seams` (per-step spans split at
  each forward's end, their medians from step 2 on, and the VAE tile-assembly time) and, for
  Wan2.2, `seamInputCheck` (the transformer's owned input bytes against the expected total); a new
  Wan2.2-only **seam probe** button measures one step's host work on full-size arrays and an
  upload and readback of the same bytes as one forward, kept in the top-level `seamProbe[]`. The
  JSON is now `karume-wan-browser/6`. `tools/wan-seams/main.ts` is the Deno twin: it runs the probe
  and a text-to-video generate per frame count and writes `karume-wan-seams/1`.
- Release tooling: `tools/release/hf-upload.zsh upload` first reads `provenance.license` from every
  container of the directory (`tools/release/container_license.ts`, needs Deno) and uploads nothing when
  one carries the undeclared-license mark (`NOASSERTION`, or a value such as `unknown`, in any case), when
  a part 0 cannot be read, or when the directory has no container. A direct `hf upload` bypasses this
  check.
- `SessionOptions.attentionRowBlockMaxBytes` (`@karume/runtime`): an optional cap, in bytes, on each
  temporary buffer of the attention row blocks (the score matrix of one block and its row statistics,
  each — not their sum). Attention that materializes the score matrix (the fused `attention` op, the
  state form, and the decomposed attention window) already splits the query rows into blocks that fit
  the device's `maxStorageBufferBindingSize`; with this option the blocks also fit the given budget,
  which lowers the memory peak at the attention step in exchange for more dispatches. Outputs are
  bit-identical to the run without a budget, and omitting the option leaves pipelines, keys and
  memory unchanged. A budget smaller than one query row of a graph is rejected when that shape is first
  planned (a `run`), naming the budget; non-positive or non-integer values are rejected at session
  construction. The pipelines (`@karume/models`) do not expose it.
- `EstimateOptions` accepts `attentionRowBlockMaxBytes`, `attentionCompute` and
  `attentionScoreStorage` with the same values and checks as `SessionOptions`, so the estimate splits
  attention the way the session will (omitted seats are estimated as `"f32"`, the runtime default).
- `@karume/models`: `UMT5_SOURCES` (`@karume/models/umt5`) and `WAN_SOURCES` (`@karume/models/wan`),
  both also in the barrel and folded into `KARUME_SOURCES`, pin the distributions first published
  with this release: `UMT5_SOURCES["umt5-xxl"]` is `hdae/karume-umt5-xxl` and
  `WAN_SOURCES["wan2.2"]` is `hdae/karume-wan2.2`. Pass them to `Umt5Encoder.fromPretrained` /
  `WanTi2vPipeline.fromPretrained` to follow the revisions this package version was verified with;
  calling those without `ref` names the table in the error. `karume-wan2.1` is not published, so
  `WAN_SOURCES` has no Wan2.1 key and `WanPipeline` still takes a local copy.
- Exporter (`karume`): `UnsupportedAtenOpsError` gains `reports`, one `UnsupportedOpReport` per
  unsupported op. Each report gives the op's occurrence count and its Core ATen membership
  (`core_aten` / `non_core_aten` / `non_aten`, read from the installed torch's `torch.Tag.core`
  rather than a hand-kept list). It also gives the innermost modules the op came from
  (`nn_module_stack`, grouped by class with the first path), plus the number of nodes that have no
  module stack. The error message lists the same facts, with a legend that says when adding the op
  to the vocabulary needs an ADR (Core ATen ops included when they break an execution-model
  invariant). The existing `.ops` mapping keeps its shape.
- Gemma 4 recipe: the regular (non-QAT) recipe takes `--model e2b|e4b` like the QAT recipe (default
  `e2b`, unchanged). This builds E4B series and an `e4b` entry of `karume-gemma4`
  (`dist.py --pipeline gemma4 --model e2b --model e4b`). E4B ships no drafter, and it reuses E2B's
  tokenizer series once their upstream sha256 match. The checkpoint is now loaded into a model built
  on the meta device, so loading no longer holds a second f32 copy of the weights (about 35 GiB for
  E4B). Graphs and weights are unchanged. The published `karume-gemma4` still carries E2B only.
- `tools/gpu-lab` (`deno task bench:gpu-lab`): a local Chrome (WebGPU) page. **1. sweep**
  runs `runGeometrySweep` and saves the `karume-geometry-sweep/2` record; **2. profile**
  derives a `GeometryProfile` from one or more sweeps of one adapter (the rules of
  `deriveGeometryProfile`) and exports it as TypeScript, injection JSON or a registration command;
  **3. Anima** generates on an injected, built-in or stored-and-matched profile, records per-stage
  wall and GPU time, the DiT residency and the PNG sha256, and A/Bs the default geometry against
  the applied table; **4. Wan** runs Wan2.1 / Wan2.2 and saves a clip as a zip of numbered PNGs
  (its JSON is `karume-wan-browser/6`). The server listens on loopback only, sends cross-origin
  isolation headers, serves the local `models/` mirrors read-only (`--source`, `--wan-source`,
  `--wan22-source`, `--umt5-source`) and refuses to start when an explicit directory has no
  `karume.json`.
- `tools/geometry-sweep`: the Deno CLI of the GEMM tile-geometry sweep
  (`deno run -A tools/geometry-sweep/main.ts [--set quick|quick+|full] [--op …] [--case …]`,
  default `quick+`; the record is `karume-geometry-sweep/2`) and its `profile` subcommand, which
  derives a geometry profile from sweep records and writes the formatted table to
  `packages/runtime/src/kernels/geometry-profiles/<id>.ts`. `tools/anima-residency/profile.ts` is
  the Deno twin of the gpu-lab Anima tab: it builds Anima once with `residency: "transformer"`,
  prints each stage's wall and GPU time and writes the tab's JSON format.
- `examples/wan` (`deno task demo:wan`): a one-shot CLI for `WanPipeline` and, with
  `--generation wan2.2`, `WanTi2vPipeline` that writes one clip as numbered PNG frames under
  `outputs/examples/`. Without `--source` it reads the local mirror (`models/karume-wan2.1` /
  `models/karume-wan2.2`) and prints the `dist.py` command when it is missing; `--source` takes
  another directory or a Hugging Face repository (its `main` revision). `--quant` takes a key of
  the manifest's `quants`, `--text-encoder gpu|precomputed` picks the route, `--prompt` /
  `--negative` take free text or a name from the embedding asset, `--umt5-source` points at a local
  umT5 mirror, and `--swap-text-encoder <dir | owner/name@<40-hex commit>>` replaces umT5 with a
  compatible encoder (a bare repository name is rejected). The output directory names the quant
  (`default` without `--quant`), the prompt and the route. Contradictory flags and out-of-range
  values are rejected before any weight reaches the GPU.

### Changed

- `karume-birefnet-hr` / `karume-lucida` (republished with this release): the Swin shifted-window
  attention masks are stored as a table of the 4 distinct windows plus a per-window index and built in
  the graph, and the zero padding is no longer baked as constants. Outputs are bit-identical. The
  resident weights drop to 431 MiB (HR `f16`, was 509 / 706 MiB at 1024² / 2048²) and 842 MiB (Lucida
  `f32`, was 919 / 1,116 MiB), and the 1024² and 2048² models of each repository share their weight
  parts, so a repository is less than half its former size.
- `@karume/models` ships `THIRD_PARTY_NOTICES.md`: the functions ported from diffusers (Apache-2.0)
  and Pillow (MIT-CMU) are listed with the upstream license texts, and each ported function carries
  a notice comment naming its upstream source.
- Every pipeline now composes its session options through one shared rule (explicit > quant
  declaration > runtime default) and rejects, before fetching weights, a manifest `session` key the
  family does not accept; previously the non-Gemma families passed any declared key through to the
  runtime. All published quants are accepted unchanged.
- Every pipeline now derives its GPU feature requirements from the effective session options (the
  quant's `gpuFeatures` plus `shader-f16` when an `"f16"` compute path is in effect), requests them
  when it acquires its own device, and checks them on a shared `gpu` before fetching weights.
  Gemma 4 pipelines previously ignored a quant's `gpuFeatures` declaration. Published distributions
  request the same features as before.
- Gemma 4 QAT recipe: E4B gains the `i4-gemvpar` and `i4-fast` quants (the same declarations as
  E2B) and now defaults to `i4-fast`; the E2B and E4B `i4-fast` declare
  `stateAttentionReduce: "parallel-fused"` instead of `"parallel"`. On an Intel Arc B570, `i4-fast`
  cut GPU decode time per step by 49.3% (E2B) and 41.7% (E4B) against `i4`, and no single flag was
  slower on its own. Rebuild the distribution to pick up the new quants; no requantization is needed.
- The BiRefNet 2048² GPU tests (`birefnet-hr-2048-f16`, `lucida-2048` and `lucida-2048-f16`) are
  skipped explicitly on the Intel Arc B570 environment key (`deno-intel-graphics-bmg-g21`), where
  one `deform_conv2d` dispatch exceeds the Linux xe driver's 5 s job limit and the resulting
  device-lost panic would stop the whole test process. The skip is per environment key and
  announced at registration; the asset-completeness test still runs, and other machines run the
  series as before.
- Anima's `stage` event now marks the start and end of a stage. On the default per-stage path these
  are still the points before the session is built and after it is released; for a DiT carried over
  and kept (`"transformer"`), the `transformer` stage's start and end no longer bracket a weight load
  or a release. With `"per-stage"` the release of a carried-over DiT happens inside them, and after
  an out-of-memory eviction so do the release and the reload.
- Irodori generation is faster: the DiT's conditioning keys / values, which do not change across
  denoising steps, are now computed once per generation instead of in every forward pass. On an
  Intel Arc B570 with the default `i8-a8` quant, a voice-clone generation took 12.7% less wall time
  and a 30-second utterance 5.0% less; the waveform is bit-identical and the observed peak of GPU
  buffer memory is unchanged. This needs a distribution in the new layout (see **Breaking**).
- GEMM tile geometry is now selected per adapter from built-in static profiles (ADR 0115), chosen
  once at session construction from the adapter's vendor and architecture; nothing is measured at
  run time. Adapters without a profile get byte-identical shaders and pipeline keys as before.
  Apple `metal-3` under Chrome gets a profile measured on an M2, covering linear / matmul / bmm,
  fused attention, conv2d and the i8a8 linear and attention kernels; it is selected automatically
  only when the adapter also reports the description `Apple M2` (Chrome does so with
  `chrome://flags/#enable-webgpu-developer-features`; Deno always does). Without it, Apple adapters
  keep the default geometry, which is the best on an Apple M5, and the table can still be injected
  with `acquireGpu`. NVIDIA `blackwell` under
  Chrome gets a profile measured on an RTX 5070 Ti that changes the i8a8 linear and attention
  tiles (the 512² DiT stage of the default quant took 1.14 s of GPU time instead of 1.36 s) and the
  linear / matmul / bmm rows for M 129–512; f32 attention, conv2d and M > 512 keep the default.
  Outputs stay
  bit-identical across geometries. Both built-in profiles now carry seven `gemmRows` rules
  (M ≤ 16 / 32 / 64 / 128 / 256 / 512 / > 512, ADR 0116) instead of the default table's three,
  each measured with linear, matmul and bmm cases; the default table is unchanged. On an M2
  under Chrome, the 512² DiT stage of Anima's `f16`
  quant took 45 s instead of 80 s (GPU time 44 s instead of 77 s) and the default quant 71 s
  instead of 82 s; the PNG bytes are unchanged. Measured again under Chrome 154 with the
  seven-rule table, the same stage took 43 s instead of 52 s (GPU time 42 s instead of 51 s):
  the default f32 linear and QK geometries on the M2 ran faster under Chrome 154 than under
  Chrome 153 (same WGSL), so the table's gain is smaller there; the PNG bytes are still
  unchanged. On an RTX 5070 Ti the same A/B leaves the `f16` DiT stage unchanged (2.88 s of GPU
  time either way, because the NVIDIA profile changes only the i8a8 tiles and the M 129–512 rows)
  with identical PNG bytes.
- `@karume/runtime`: the memory estimate (`estimateGraphMemory` / `PreparedModel.estimate`) now
  counts the internal temporaries of the fused `attention` op — the score matrix and row statistics of
  each row block, and the int8 quantization buffers of `attentionCompute: "a8"` — with the same
  functions the session uses, so `workspaceBytes` and `peakAccountedBytes` can grow for graphs with
  that op (for example the Wan2.2 transformer). Combinations a session rejects (an additive mask or
  grouped query attention with `"a8"`, a head dimension or key length beyond the int32 accumulation
  bound of the int8 path, a non-f32 seat on the state form) are now rejected by the estimate too.
  Without `maxStorageBufferBindingSize`, some graphs with that op are now rejected (see **Breaking**).
  The second entry of `unaccounted` now names only the linear int8 quantization buffers. The estimates
  the Anima and Gemma pipelines use are unchanged.
- BiRefNet_HR: `segment()` now scales the matte back in the order its upstream uses — the sigmoid is
  rounded to 8 bits at the graph's resolution, then resized with 8-bit bicubic resampling that
  matches Pillow's `BICUBIC` bit for bit (`postprocess: "u8-pil-bicubic"`). It used to take the
  floating-point antialiased bilinear path that Lucida's upstream uses (`"float-bilinear"`, still
  Lucida's). Rounding stays half-up (upstream truncates). Only the contour changes, and only when the
  image size differs from the model's resolution: on the seven of eight test images with a detected
  foreground (the eighth had none and did not change), the alpha inside the contour band moved by
  0.3–2 steps on average and by up to 25 steps (8-bit), and all eight pairs were indistinguishable
  in a blind A/B. At the model's own resolution the output is effectively unchanged (ADR 0125).
- `@karume/runtime`: the parallel GEMV path now covers the linear shapes of Gemma 4 E4B, regular and
  QAT. This path is `linearGemvReduce: "parallel"`, together with the `fuseLinearStaticQuantize` /
  `packedStaticQuantize` paths that depend on it. Before, every E4B linear silently ran the
  sequential kernel, so these options had no effect on E4B. The E4B entries reuse the lane counts
  of E2B's matching layers; they were not tuned on E4B.
- `@karume/models`: the pinned revisions move. `ANIMA_SOURCES` (`anima`, `anima-extra`) points at
  revisions that only update `README.md` / `NOTICE.md` (which now carry the rights-grant text);
  `karume.json` and the weights are byte-identical. `IRODORI_SOURCES` (both repositories, in the
  `dit_context` layout), `GEMMA4_SOURCES["gemma4"]` (whose `i4-gemvpar` / `i4-fast` quants now
  declare `stateAttentionReduce` `"parallel"` / `"parallel-fused"`) and `BIREFNET_SOURCES`
  (`birefnet-hr`, `lucida`, as `birefnet/2`) point at the repositories republished with this
  release (see **Breaking**).
- Exporter (`karume`): with the default `include=None`, `fake_quant_int8` now also rounds
  `nn.Conv3d` weights (per output channel, like `Conv2d`), to go with the new `conv3d` op. If a
  model uses a `Conv3d` weight in any form other than the `conv3d` op (for example on the host),
  narrow the targets with `include`, or that weight is rounded too.
- BiRefNet recipe: `python -m birefnet.export` now finds the checkpoint by the revision in the
  `--model-dir` download record, and falls back to the directory name only when that revision is
  not in the table. It fails when the two point to different checkpoints. Before, a renamed
  BiRefNet_HR directory could still write the retired `f32` series. `dist.py --pipeline birefnet` /
  `--pipeline lucida` now require every container to name that checkpoint's pinned upstream
  revision. Before, the containers only had to agree with each other. So a series from the other
  checkpoint or from another revision is refused, even when the distribution has a single seat.
  The default seat must be the checkpoint's own storage type, and anything else raises
  `DistError`. The recipe functions `export_series`, `default_out_dir` and `birefnet_series_name`
  no longer default `dtype` to `f32`.
- Release tooling: the fragmentation table of `tools/release/hf-upload.zsh` gains `ranges=`, the
  number of byte ranges a download actually fetches (from the reconstruction's `fetch_info`), next
  to `terms=`, so repeated references such as all-zero chunks can be told from real
  fragmentation. A reconstruction response without `fetch_info` is now reported as `FAILED`; the
  MiB/term verdict is unchanged.

### Fixed

- BiRefNet model cards (`karume-birefnet-hr` / `karume-lucida`): the GPU total had been converted at
  1,000 MiB per GiB, so the published `f32` figures (about 1.7 / 4.1 GiB at 1024² / 2048²) were
  overstated. The figures were re-measured on 2026-10-16 after the window-mask change (Lucida `f32`
  about 1.6 / 3.8 GiB, BiRefNet_HR `f16` about 1.2 / 3.4 GiB at 1024² / 2048²) and now count
  weights, intermediates, input and output readback; the cards republished with this release carry
  them.
- `@karume/runtime`: a long `run` no longer lets the host queue an unbounded number of command
  buffers ahead of the GPU. Between steps it places a completion marker every 64 submits since the
  last fence and waits once more than two markers are outstanding (under Deno the marker itself
  blocks until the queue drains). `enqueue` is unchanged: it neither places markers nor waits, so
  non-awaited enqueues keep their call order. This fixes a device loss midway through very long runs
  (the Wan2.2 reference quant at 1280×704×121 on an RTX 3080 Ti under Deno). Outputs are
  bit-identical.
- `@karume/runtime`: work on a lost or destroy-requested device now fails at the call instead of
  appearing to succeed. Session construction checks the device on entry and again just before it
  resolves; a graph that uploads no weights (no initializers, or only `sharedWeights`) used to
  return a Session bound to a lost device. `run`, `enqueue` and `enqueueRead` reject with
  `GpuDeviceLostError` at admission; a run or enqueue without outputs could resolve successfully on
  a lost device. If the device is lost while `GpuContext.beginBatch` waits for an earlier batch, it
  no longer opens a batch that holds the batch lock. If the device is lost while
  `GpuContext.createResident` checks its allocation, it no longer returns an unusable tensor whose
  failure only showed at the first write or read.
- `@karume/runtime`: recovery after a non-fatal out-of-memory error. When the GPU work of a `run`
  or batch fails, for example because an allocation ran out of memory, the runtime now drops the
  params, execution plan and intermediate buffers that call newly cached. Before, the same `run`, or
  a later batch of the same shape, kept failing with validation errors after memory was freed,
  until the entry was evicted or the Session was rebuilt. Host-side failures (invalid inputs,
  pre-run checks) keep the cache as before. The dp4a canary behind `attentionCompute: "a8"`
  likewise no longer remembers a transient out-of-memory failure for the life of the `GpuContext`.
  A numerical mismatch or a device loss is still remembered.
- `@karume/runtime`: Session construction copies its `SessionOptions` (including `submitPolicy`) on
  entry and reads only the copy. Changing the options object while construction awaits can
  therefore no longer build a session with a combination the checks reject, such as
  `linearGemvReduce: "sequential"` with `packedStaticQuantize: true`. The submit scheduler also
  keeps its own copy of the policy. `DEFAULT_SUBMIT_POLICY` is now frozen: its `readonly` type
  already disallowed assignment, which now throws in strict mode. Before, an assignment silently
  changed every session that used the default and could remove the submit cap.
- `@karume/runtime`: a weight borrowed through `SessionOptions.sharedWeights` must now have the same
  declared dtype as the lender's weight. A mismatch throws `ExecutionError` at construction, before
  any buffer is allocated. Before, a borrower could declare an f32 weight as i32 or bool and get its
  bytes reinterpreted (1.0 read as 1065353216). The only published pair, the Gemma 4 E2B drafter's
  `lm_head`, is f32 on both sides and is unchanged.
- `@karume/runtime`: when a kernel's 32-bit index math would wrap, the session is no longer built
  and it fails with an error whose `name` is `CodegenError`, naming the limit; it used to read or write the wrong elements
  silently. This covers `linear` (including int4 `w4a8`) and `embedding` weights with ≥ 2^32
  logical elements; conv inputs, batched outputs or weights with ≥ 2^32 elements; `conv1d` /
  `conv2d` axes where input length + 2·padding > 2^31 − 1; and `conv_transpose1d` kernels, input
  lengths or output length + padding > 2^31 − 1. A grid-stride dispatch whose element count +
  stride > 2^32 (a GPU hang before) now throws `DispatchLimitError`. `upsample_bilinear2d` now
  clamps its last source index to `in − 1`, so an axis longer than about 2^24 stops reading the
  next plane at the edge. Published models are far below these limits, and their outputs and
  sha256 references are unchanged.
- `@karume/runtime`: three memory-estimate fixes. A decomposed attention window that the session
  runs in row blocks is now counted in its fused form. A graph whose unfused score matrix exceeds
  the binding limit therefore gets an estimate instead of an exception, and such a window adds its
  output to `workspaceBytes`. `peakAccountedBytes` now includes every prefill bucket shape allowed
  by `generation.chunkBuckets`; a bucket can need more than the full-length prefill and was
  underestimated. Gemma 4's `estimateSessionMemory` passes its buckets, and the default E2B
  estimate is unchanged. Attention row blocks, in the session and in the estimate, are now sized by
  the larger of a score row and its row statistics. Degenerate shapes, such as key length 1 in f32
  or below 4 in f16, that fit when split are no longer rejected at allocation.
- `@karume/runtime`: stricter container and IR input checks. `openContainer` rejects, before
  reading it, a `krg` whose graph descriptor declares a constant region above the 1 GiB part
  ceiling. The container binding behind `openContainer` / `openMemoryContainer` keeps graph,
  initializer and supply names in null-prototype maps, so a name like `__proto__` no longer
  replaces a map's prototype in browsers: a weighted graph used to fail with a missing supply, and
  a weightless graph vanished from the result. A quantized weight (`int8-sym` / `int4-sym-g`) whose
  row count is 0 is rejected with an explicit message; int4 used to fail later in CPU decoding with
  a NaN row length. `parseIrDeclarationValue` rejects arrays with holes (for example `new Array(1)`
  as a shape) with an `IrError` naming the path. Input from `JSON.parse` has no holes, so file input
  is unaffected.
- `@karume/hub`: `prefetchAssets` now emits `complete` exactly once for every ref it is given,
  including refs served by a local directory source, which it still does not read or cache. Model
  loading measures progress against the total size of every file it fetches. From a local mirror,
  or a setup mixing HF and local sources (swapped components, cross-repository references), the
  last `loaded` used to fall short of that total, and a local distribution without assets sent no
  progress at all. Progress now reaches the total.
- `@karume/hub`: an `onProgress` listener that throws no longer fails the load. Every progress
  notification of `fetchAssets` / `prefetchAssets` now isolates the listener and reports the
  exception with `console.warn`. This covers the progress that `@karume/models` loads aggregate
  through these calls. Before, an exception thrown on a `downloading` notification was only warned,
  but one thrown on `complete` rejected the whole load and stopped the other files' downloads.
- `@karume/hub` cancellation: `prefetchAssets` checks the `AbortSignal` again after each file is
  warmed, so during a warm-cache prefetch, files already in flight (up to four) no longer emit
  `complete` after the abort. `openAsset` also checks the signal after the file is opened. A
  warm-cache hit makes no network request, so an abort during the open used to still return a
  reader; it now rejects with the signal's reason.
- `@karume/hub`: the reader `openAsset` returns now rejects any `read` outside the ref's declared
  `size`, or with a negative or non-integer offset or length, from every source. Before, only the
  local directory source checked this. On HF, a ref that declared a smaller `size` for the same
  sha256 could read the rest of a warm cache entry beyond its declaration.
- `@karume/hub`: an HF source copies the `repo`, `hubUrl` and `revision` of the `HubRepoRef` given
  to `loadManifest` when it is created. Mutating that object afterwards, even while the revision is
  still resolving, no longer sends later fetches to another repository or host while `loaded.repo`
  still names the original.
- `@karume/hub`: building the `available` labels for a `parseManifest` error took time quadratic in
  the number of `weights` entries. It ran before the size-limit check, so one manifest under 1 MiB
  could block the main thread for a long time. The scan is now linear. The `models`, `quants` and
  `weights` lists in `available` are cut at the table size limit (32 each), and the error message
  says so when they are cut. A manifest that passes the checks always gets complete `available`
  lists.
- `@karume/hub` is now free of import-time side effects. `DistributionSource` and `LoadedManifest`
  no longer bind their internals in `static` blocks that run when the module is evaluated. A bundle
  that imports only `parseManifest` from the barrel used to keep both classes; now they are
  tree-shaken. A hand-built or copied handle that never went through the constructor now fails
  with an `Error` that says so, where it used to fail with a bare `TypeError`.
- `@karume/models`: Gemma sampler and stop settings are type-checked before use, which closes
  silent misbehavior with untyped JS / JSON input. `logitBias` must be an array of `[token, bias]`
  pairs whose bias is a finite number or `-Infinity`: a string bias such as `"0"` used to be
  concatenated into the logit (`1 + "0"` = `"10"`), and `null` / `true` were read as 0 / 1.
  `stopStrings` must be an array of strings without holes: `"END"` used to be split into
  characters, `[123]` matched `"123"`, and holes in a sparse array were dropped. Violations throw
  `ModelInputError`; `chat` and `Gemma4ChatSession.send` check before copying the settings.
- `@karume/models/anima`: classifier-free guidance multiplies by the scale rounded to f32, as torch
  does, in Euler and DPM++ 2M; a scale not exact in f32 (e.g. 1.1) now matches torch in the last
  bit, while the published defaults (1 / 4) give byte-identical images. A `guidanceScale` finite in
  f64 but infinite in f32 throws `ModelInputError` before GPU work, and each denoising step checks
  the updated latent: a non-finite value (e.g. guidance 1e38 overflowing in the CFG mix) throws
  naming the step instead of reaching the VAE, where it could be clamped into normal-looking
  pixels.
- `@karume/models`: `normalizeToNchw` rejects with `ModelInputError`, before allocating the output,
  a `mean` / `std` that is finite but overflows f32 during normalization (e.g. `std` =
  `Number.MIN_VALUE`, or `mean` = `Number.MAX_VALUE`). Such values used to return planes of
  `Infinity` / `NaN`. Ordinary model coefficients give the same values as before.
- `@karume/models`: tokenizer and symbol-table assets are validated more strictly at load, so a
  malformed or tampered distribution fails instead of producing wrong ids: Irodori added tokens
  must lie inside the vocabulary and match its spelling, and its 256 byte tokens must be
  `<0x00>`…`<0xFF>` in order; Gemma / EmbeddingGemma added tokens may not share an id or reuse an
  in-vocabulary id under another spelling; SBV2 `symbols.json` must keep `blankId` inside the tone
  and language tables, and its relative-position settings must define the log buckets (an
  undefined combination produced NaN gather indices that became 0). The published distributions
  pass every check.
- `@karume/models`: construction rejects more mismatched graphs and settings before any GPU work:
  SigLIP 2, BiRefNet and Depth Anything graphs whose `pixel_values` is not f32, a SigLIP 2 pooled
  output that is not f32 `[1, hidden]`, image mean / std declared in those manifests or an Irodori
  `initScale` that overflows f32, and generation graphs that reuse the input-length symbol for the
  selected rows. These used to fail only after the device, sessions and weights were set up (or
  after a GPU run, on non-finite output).
- `@karume/models`: `fromAssets` without a `gpu` now checks the quant's declared `requiredLimits`
  against the device it acquired, as `fromPretrained` and a shared `gpu` already did, in Anima,
  SBV2, Irodori, SigLIP 2, BiRefNet, Depth Anything and the vowel detector. A device below the
  declaration fails at construction with a message naming the limit (the acquired device is
  destroyed) instead of later in session construction with a low-level buffer error, or not at all
  when the declaration exceeded the real need.
- `@karume/models`: `decodeWav` rejects with `ModelInputError` a RIFF container whose chunk walk
  does not end exactly at the RIFF logical end: a 1–7 byte fragment left before the end (such as a
  4-byte `JUNK` header), which also catches headers misread after an odd-length chunk written
  without its pad byte. A last chunk missing only its pad byte is still accepted.
- `@karume/models`: text and audio front ends no longer block the thread for seconds on
  pathological inputs; outputs are unchanged. Anima's Qwen2 BPE uses Gemma's merge queue (an
  8,000-character unbroken piece took about 1.1 s); added-token matching uses a trie built once per
  tokenizer (Gemma, Irodori, Anima, Wan); Irodori strips nested outer brackets in linear time; SBV2
  spreads phonemes over characters in closed form (a 200,000-character word took about 19 s); the
  vowel detector rejects over-limit audio before feature extraction (a 600 s clip took about 3.5 s
  first). A single Gemma text fragment beyond about 130,000 tokens reaches the capacity check
  instead of throwing an engine `RangeError`.
- `@karume/models`: loading and failure paths. A manifest whose selected containers share a part
  file now loads (the prefetch plan listed it twice and failed with `ManifestReferenceError`);
  `components` replacements are looked up by own keys only, so inherited properties are ignored;
  when a Gemma 4 PLE row read fails, no new reads are issued and the error is raised after the
  in-flight reads settle, keeping the 16-read concurrency limit; a vowel-detector session dispose
  that fails after a run error no longer replaces it (an `AggregateError` carries the run error
  first).
- Exporter (`karume`): constant folding no longer bakes in values that depend on the length of a
  symbolic axis. Folding now excludes by structure the forms whose result depends on a position
  along a symbolic axis: indexing that axis with an index tensor (`arange(T)[tensor([-1])]`),
  slicing it with a negative start (`arange(T)[-2:]`), `cat` along it, `repeat` of it more than
  once, and `bmm` contracting over it. The two-point check can pass by coincidence on these forms,
  so such exports used to succeed and then silently give different values at other lengths. These
  forms now lower to runtime ops, or fail loudly as unsupported ops. As a result, `cat` / `bmm`
  along a symbolic axis, which the two-point check used to reject as non-commuting, now export.
  Indexing with a boolean / uint8 mask is also excluded from folding; it already failed before,
  and now fails as an unsupported op. In the exporter and recipe test suites, the folding of
  existing graphs is unchanged.
- Exporter (`karume`): after re-reading what it wrote, `publish_container` now applies the
  whole-graph IR acceptance rules (duplicate outputs, forward references, unbound symbols). This
  covers every path through it: `publish_model`, graph surgery and `karume migrate`. On a violation
  it raises `PublishError` and installs nothing. Before, a graph edited after export could be
  published as a `.krm` that the runtime rejects. Distributions were not affected, because
  `karume dist` and `karume verify` already ran these checks. Also, `to_external_states_form` now
  derives `symbols` again after it removes the K/V inputs. Before, a length symbol that only those
  inputs bound was left unbound, and both the Python and the runtime parser rejected the graph.
- Exporter (`karume`): the Python container reader and writer, and `karume verify`, now accept
  exactly what the runtime accepts. Newly rejected: `rowAxis: 1` for the `i4` / `i2` / ternary
  codecs (including when an explicit `Encoding` is given to the writer); piece part numbers that go
  down; `version: true` and `packing.blockElements: true`; the JSON key `__proto__` anywhere, and
  empty asset names; block counts (const plus weight blocks) above the runtime's limit; non-ASCII
  digits in dimension expressions (such as `'T+２'`). The runtime already rejected all of these, so
  such files used to pass in Python and fail only in the browser or Deno. Newly accepted:
  integer-valued floats in integer fields (`0.0`, `1e0` in `permute` dims and in container
  `index` / `offset` / `length` / `rowAxis`), which the runtime reads as integers and Python used to
  reject.
- Exporter (`karume`): `karume dist` and `karume migrate` now check names the way `@karume/hub`
  does. Python's `$` also matches before a final newline, so model names, path segments,
  repositories, revisions, graph names, sha256 digests, pipeline names and block ids with a
  trailing newline (`'owner/name\n'`) used to pass, and are now rejected. The Anima recipe's
  Civitai model names are checked the same way. Repository segments that start with `.` (including
  `.` and `..`) in `--repo`, `--cross-repo` and cross-repository references are now rejected.
  Quant `label` / `description` now follow the hub parser: `null` is rejected (it used to be read as
  "not set" and produced a manifest the hub rejects), and empty, whitespace-only and multi-line
  values are now accepted, as the hub accepts them.
- Exporter (`karume`): the model card that `karume dist` writes now identifies a file by
  repository, revision and path, as the hub does. Two components can reference the same relative
  path from different repositories or revisions (own vs. borrowed); the card used to count only one
  of the two files, so the download size was understated and a borrowed source could drop out of
  the attribution. The per-container asset sizes are fixed the same way. In the quant table, `|` in
  a label or description is escaped, and runs of whitespace (newlines included) are folded into
  one space, so a row no longer splits or shifts columns. A blank field is shown as `—`.
- Exporter (`karume`): `karume migrate` checks its input more strictly. Paths in an old
  (`karume/4`) manifest go through the hub's path grammar, and a declared file whose real path
  (after symlinks) is outside the input repository is refused, both before anything is written;
  before, `../` or absolute paths could place new `.krm` files outside the output directory. Each
  legacy tensor's safetensors dtype and shape are checked against the IR declaration (weights,
  scales, and PLE shard values and scales); before, 4 bytes of `I32` were accepted as an f32 `[1]`
  weight and silently reinterpreted. A stored dtype the old writer never produced is rejected with
  a message that names it. Whole-repository migration is assembled in a staging directory and
  installed only when every component, every copied file and the manifest succeed; before, a
  failure left a partial output that blocked the same command from running again.

### Breaking

- `@karume/models`: `GenerationSequence` gains a required `fork()` method. Code that implements the
  type itself (for example a `Gemma4ChatSessionHost` whose `sequence()` returns its own object) no
  longer type-checks until it provides `fork()`.
- `@karume/runtime`: `SessionDiagnostics` gains the required fields `geometryProfile` and
  `lastRunPipelines`. Code that receives the type is unaffected; code that builds a
  `SessionDiagnostics` itself (a test double, for example) must supply them.
- `@karume/models`: the non-Gemma families now reject, before fetching weights, a manifest `session`
  key their family does not accept, where 0.13.x passed it through to the runtime (see **Changed**).
  Every published quant is accepted unchanged; only a locally built or hand-edited distribution that
  declares such a key stops loading.
- `@karume/hub`: the manifest `session` vocabulary gains `stateAttentionReduce` (`"sequential"` /
  `"parallel"` / `"parallel-fused"`), composed like the other quant knobs (explicit > quant
  declaration > runtime default). Readers of 0.13.x reject a manifest that declares it as an unknown
  `session` key, so a distribution rebuilt with the new recipes needs this release's hub / models.
  `karume-gemma4` is republished with this release and declares the key (`GEMMA4_SOURCES` pins that
  revision), so 0.13.x readers reject the new revision; their own pinned revisions are unaffected.
  `karume-gemma4-qat` is not published.
- `@karume/models`: Gemma 4 pipelines no longer apply a built-in `stateAttentionReduce: "parallel"`
  default. The attention reduction now comes from the explicit option, else the selected quant's
  declaration, else the runtime's reference `"sequential"`. As a result the `i4` quants (regular and
  QAT), `fromAssets`, and every quant of a distribution built before
  this change (one that does not declare the key) run the reference attention path; pass
  `stateAttentionReduce: "parallel"` to keep the previous behaviour. The rebuilt recipes declare it explicitly: `i4-gemvpar` declares
  `"parallel"` (unchanged behaviour), and the `i4-fast` quants (regular and QAT) now declare
  `"parallel-fused"` (same summation order as `"parallel"`; on an Intel Arc B570, regular E2B
  GPU decode time −47.9% against `i4` with the reference attention, versus −46.9% with
  `"parallel"`, with identical tokens).
- `@karume/models`: `AnimaGenerateEvent` gains a fourth member, `{ kind: "residency" }`. TypeScript code
  that handles the three previous kinds and narrows the remainder with `else` no longer type-checks;
  add a `residency` branch. The event is only emitted when `residency: "transformer"` is used or a
  resident DiT exists, so default-path event sequences are unchanged at runtime.
- Irodori distribution layout: the DiT is split into two graphs, and the manifest `weights` gain a
  `dit_context` component (in all four weight series, f32 / f16 / i8 / i4) that takes the three
  conditioning states; `dit` now takes the conditioning keys / values it produces instead. The
  `i8+dit4` quant takes both DiT graphs from the int4 series. This release's `@karume/models` rejects a
  distribution without `dit_context` as a missing component before any weight bytes are fetched,
  and older releases cannot run the new layout. This release republishes both Irodori repositories
  in the new layout and pins `IRODORI_SOURCES` to them; 0.13.x keeps its own pins to the old layout.
- `@karume/models`: `IrodoriRunComponent`, and with it the Irodori `stage` event's stage names, gain
  `"dit-context"` (run once per generation, before the DiT loop). TypeScript code that switches
  exhaustively over the previous eight names no longer type-checks.
- `@karume/models/birefnet`: the pipeline contract is now `birefnet/2`, and `pipelineConfig` gains a
  required `postprocess` (`"u8-pil-bicubic"` or `"float-bilinear"`; anything else is rejected).
  This release's `BirefnetPipeline` rejects a `birefnet/1` distribution — including the
  `karume-birefnet-hr` / `karume-lucida` revisions published with 0.13.0 and earlier — as an
  unsupported major; rebuild a local mirror with `dist.py --pipeline birefnet` /
  `--pipeline lucida`. This release republishes both repositories as `birefnet/2` and pins
  `BIREFNET_SOURCES` to the new revisions.
- `karume-birefnet-hr` (republished with this release) carries only the `f16` quant, which is also
  the default. The upstream BiRefNet_HR checkpoint is stored in f16, so the former `f32` seat held
  the same values at nearly twice the resident weight memory (919 MiB against 509 MiB at 1024²).
  `quant: "f32"` is rejected as an unknown quant; omit `quant` or pass `"f16"`. The matte logits
  of the `f16` seat are identical to the former `f32` seat's on the reference images.
  `karume-lucida` keeps `f32` (the default) and gains `f16`.
- `@karume/runtime`: `OpenedContainer.extractGraph()` now extracts only from a container opened from
  a `krm`. On a container opened from a `krg` it throws `ContainerFormatError`: a `krg` has no
  document that carries the hash of its whole constant region, so the copy cannot be verified.
  Extraction also checks, on every input, that the constant region read back has the declared
  length. Extraction from a `krm` is unchanged.
- `@karume/runtime`: the memory estimate (`estimateGraphMemory` / `PreparedModel.estimate`) now
  throws in three cases where it used to return numbers. (1) Without `maxStorageBufferBindingSize`, it
  counts the fused `attention` op only when its row-block count is the same on every device — the
  score matrix and the row statistics each fit one block under the WebGPU core default (128 MiB),
  or `attentionRowBlockMaxBytes` is at most that default — and otherwise rejects the graph, asking
  for the granted `maxStorageBufferBindingSize`. (2) A state graph whose fixed physical chunk row
  count is not in the set the generation context allows for the given `chunkLength` /
  `chunkBuckets`, including extra `generation.scenarios`, is rejected; every `run` of such a shape
  was already rejected. (3) A fused `attention` combination a session rejects (an additive mask or
  grouped query attention with `"a8"`, a head dimension or key length beyond the int32 accumulation
  bound of the int8 path, a non-f32 seat on the state form) is rejected by the estimate too; such a
  session was already rejected at construction. The estimates the Anima and Gemma pipelines use are
  not affected.
- `@karume/hub`: stricter input checks reject inputs that used to load. `loadManifest` with a
  `HubRepoRef` checks the `repo` before any request or cache cleanup: it must be exactly HF's
  `owner/name` (two segments of `[A-Za-z0-9._-]`, no leading dot), the same rule as
  cross-repository references. A value such as `"someone/anima?x=y"` used to load, with the query
  swallowing the rest of the URL; it now throws `HubError`. A ref without a string `repo` (from
  plain JS or an unchecked saved config) now also throws `HubError`, where it used to throw a bare
  `TypeError`. When an HF source resolves a branch or tag, the response must be a 40-character
  lowercase hex commit SHA: a non-conforming mirror or custom `fetch` that answers
  `{ sha: "main" }` used to load with `revisionSha: "main"` and re-resolve the branch on every
  later fetch; it now fails as a revision-resolution `HubFetchError` with the response in `cause`.
  On an HF load, a manifest whose cross-repository reference points at the loaded repository itself
  (at any revision) is rejected with `ManifestFormatError`; reference the file without `repo` /
  `revision` instead. `parseManifest` rejects a `pipeline` major that is not a safe integer (for
  example 400 digits, which used to parse as `Infinity`) with `ManifestFormatError`. The real
  Hugging Face Hub and the published distributions are not affected.
- `@karume/models`: a sampler spec (`SamplerSpec`, the `sampler` of Gemma 4 `generate` / `chat`,
  `Gemma4ChatSession.send` and the QAT pipeline) with a key other than `temperature`, `topK`,
  `topP`, `repetitionPenalty`, `logitBias` and `seed` now throws `ModelInputError`, naming the
  unknown key and listing the accepted ones. Unknown keys used to be ignored, so a saved JSON
  config with `minP` or a misspelled `top_p` silently sampled from the full distribution. Remove
  the extra keys.
- `@karume/models/anima`: `steps` must be an integer from 2 to 1,000. Larger values, which used to
  allocate the sigma ladder and run a loop that could not be cancelled, throw `ModelInputError`
  before GPU work; a manifest `pipelineConfig.defaults.steps` above 1,000 is rejected as an asset
  error (`Error` with the `ModelInputError` as `cause`). `generate` also rejects with `RangeError` a
  manifest `shift` whose f32 sigma ladder starts above 1 (55 of the 1,901 two-decimal values in
  [1, 20], e.g. 1.32), with either sampler: DPM++ 2M used to run every step on NaN, while Euler
  worked. The published `shift` of 3 starts exactly at 1 and is unaffected.
- `@karume/models/irodori`: a speaker reference must give at least two speaker tokens after
  patching: `IrodoriSpeakerInput.latent` needs `2 × speakerPatchSize` frames (8 on the published
  v4 / v4.1 small) and `audio` needs `(2 × speakerPatchSize − 1) × hopLength + 1` samples (13,441
  at 48 kHz). Shorter references throw `ModelInputError` at the start of `generate` /
  `generateLatent`. Latents of 4–7 frames and audio of 5,761–13,440 samples used to run with a
  one-token speaker sequence below the exported graph's minimum. Shape, row-count and sample-rate
  errors of `audio` / `latent` are now also raised there, before the text stages and the codec
  encoder run (same type and message).
- `@karume/models`: some input-caused failures that used to be a plain `Error` now throw
  `ModelInputError` (a subclass of `Error`; plain `catch` is unaffected): Gemma / EmbeddingGemma
  text with an unpaired surrogate (`encode`, and so chat rendering); an Irodori reference audio too
  short to give any speaker token, now raised before GPU work instead of after the codec encoder;
  and an SBV2 `noiseScaleW` that overflows f32, now `Sbv2InputError` (a `ModelInputError`) raised
  before the text encoder instead of after GPU execution (the noise is drawn earlier from the same
  stream, so the same seed gives the same WAV). Code that branches on `instanceof ModelInputError`
  or `err.name` classifies these differently.

## [0.13.0] - 2026-09-25

### Added

- Karume container format (`krm` / `krg`, ADR 0108, stage 1): the runtime opens a container
  (`openContainer`), admits one of its graphs (`prepareContainer`) and builds a session from its
  blocks (`createSessionFromContainer`), checking each block's sha256 when the source has not
  already verified the whole file (ADR 0109); `codecLayout` maps a
  codec name to its decode path. New types on the runtime surface: `ContainerInput`, `AssetReader`,
  `CodecLayout` and `CodecName`. The exporter gains `karume.container` (writer / reader, canonical
  JSON with ECMAScript number spelling) and `karume migrate` (old shards → `krm`). IR v2 replaces
  IR v1 (`docs/ir-v2.md`).
- Karume container format, stage 2 (ADR 0109): manifest `karume/5` puts a container behind every
  `weights.<component>.<dtype>` (`descriptor` expectations plus the part `FileRef`s); hub resolves a
  selection to containers and assets (`resolveSelection` / `selectionRefs`) and opens a container as a
  `BlockSource` for the runtime (`openContainerSource`, range reads over the warmed cache, no digest on
  a warm hit). Every pipeline's `fromPretrained` accepts `components` to swap one component for the
  same role in another `karume/5` repository (admitted before any weight bytes are fetched). Container
  assets carry a declared logical length and are read through `OpenedContainer.asset(name)`; Gemma's
  PLE sidecar becomes container assets (index schema 3 over row-aligned blocks). `karume migrate
  --manifest` converts a whole `karume/4` repository (including PLE and cross-repository references)
  and writes the `karume/5` manifest; `karume verify <container>` checks a container from the CLI.
  Every default source pin names a `karume/5` revision of its repository.
- Karume container format, stage 3 (ADR 0108): the exporter writes `krm` directly (`publish_model` /
  `export_to_file` with `provenance` and `graph_name`; PLE tables and `rope_base` become container
  assets), `karume dist` bakes a `karume/5` repository from container series,
  `karume migrate --part-bytes` picks the part length from the writer's choice set
  (256 / 512 / 768 / 1024 MiB; default 256), and the runtime gains an in-memory container
  (`openMemoryContainer`) that feeds host-built graphs and already-decoded tensors through the same
  admission and upload path as a `krm` without writing one —
  `parseIrDeclarationValue` / `IrDeclaration` are on the runtime surface so callers can build the
  declarations for it. Gemma's on-device PLE gather and Irodori's host graphs go through it. New types
  on the runtime surface: `MemoryContainerInput`, `MemoryEncoding`, `MemoryPiece`, `MemoryTensor`, and
  `BoundContainer` (the face both a `krm` and an in-memory container present to the session builder).
- Gemma 4 QAT family: `gemma4-qat` pipelines for E2B / E4B with fixed INT2 / INT4 storage, fixed
  static range quantization (SRQ) whose rounding is preserved on both CPU and GPU, PLE read back
  whole or row by row, and a chat CLI example.
- Speculative decoding for Gemma 4 (MTP): a drafter session, the `speculative` option, a
  draft/verify/commit loop whose token stream matches non-speculative decoding exactly, and a
  self-financing gate that falls back to plain decode in contexts where speculation loses.
- Range reads for assets: `openAsset` and `AssetRangeReader` in hub, a directory adapter that
  reads at an offset, and range reads over Hugging Face files once fetch-cache 0.8.0 has fetched and verified them whole
  (no HTTP Range requests).
- `Session.enqueueRead` reads graph outputs back at the batch's terminal fence; PLE can be kept
  resident on the GPU as an opt-in, with `per_layer_inputs` gathered on device.
- Chat CLI examples for MiniCPM5 and Qwen3, and a headless-Chrome benchmark page that compares
  TTFT and generation speed for Gemma 4 E2B.
- `glossary.md` and `quantization.md` under `docs/` as indexes for terminology and quantization
  methods.
- Test lanes: `deno task test:core` and `deno task test:models:<family>` split the full verify
  into a core lane and per-family lanes; `verify_lanes_test.ts` checks that every test file
  belongs to a lane. Full `deno task verify` is unchanged and remains the release gate.
- Device-keyed sha256 references: the PNG / WAV reference values live as per-environment rows
  in tracked JSON fixtures instead of constants. `KARUME_REFERENCE=write` creates the rows for
  a new machine (`rewrite` refreshes them), a machine without rows skips those cases explicitly
  and fails a reference gate (`KARUME_ALLOW_NO_REFERENCE=1` to opt out), and every run writes
  `results.json` plus the produced images / audio under `outputs/verify/<environment>/`.
- Per-environment golden tolerances and recorded measurements: the second tolerance band of the
  golden comparison (the WGSL spec band) is keyed by environment too, so a band widened for one GPU
  no longer loosens the regression net on machines that have no such row. Every golden comparison
  now records its `measurements` (largest absolute and relative difference, the band that accepted
  the output, and which stage accepted it) in `results.json` even when it passes, the eleven
  real-weight golden tests write their own `<family>-golden` results, and `tools/verify-diff` lays
  the `results.json` files collected from several machines side by side and prints what differs —
  a read-only tool, not a gate.
- A public-surface snapshot gate for the three packages (`deno doc --json` symbols against a
  tracked fixture; `KARUME_SURFACE=write` refreshes it).
- Each package now ships its README and LICENSE; this CHANGELOG.
- `ModelInputError` in `@karume/models`: one cross-family error for requests that cannot be
  accepted as given, exported from the barrel and from every pipeline subpath, so a host that
  loads several families tells a 400 from a 500 with a single `instanceof` instead of reading
  message strings. `Sbv2InputError` and `GenerationCapacityError` are now subclasses of it.
- `ANIMA_SAMPLER_TYPES` in `@karume/models` (barrel and `./anima`): the frozen list of values
  `AnimaGenerateRequest.sampler` accepts; `AnimaSamplerType` is now derived from it (same union).
- hub's `AssetProgress` carries the file's origin as optional `repo` / `revision` (the declared
  cross-repository target, or the session's repository and resolved SHA), so per-file progress can
  tell apart same-path files from different repositories; the aggregated progress stream in
  `@karume/models` keys files by (repo, revision, path) instead of `path` alone.
- English READMEs for the Anima, Irodori, SBV2 and vowel-detector example CLIs
  (`examples/<family>/README.md`: sources, options, output files and constraints), and a
  `--sampler <euler|dpmpp-2m>` option for `examples/anima`; the output file name carries the
  sampler when it is given, so sampler A/B runs no longer overwrite each other.
- Distribution legal files: re-baked Irodori repositories (`karume-irodori-v4-small` /
  `karume-irodori-v4.1-small`) ship `LICENSE.md` (MIT) and `NOTICE.md`, and `karume-sbv2-jvnv` ships
  `LICENSE.md` (CC BY-SA 4.0) and `NOTICE.md`. The export recipes split SBV2 into two pipelines by
  voice family: `--pipeline sbv2` (JVNV, with the attribution files) and `--pipeline sbv2-fn` (FN).
- The DeBERTa w8a8 mirror gate (`packages/runtime/tests/e2e_deberta_w8a8_test.ts`, ADR 0026
  decision 3): runs `linearCompute: "a8"` against the torch act-quant mirror goldens
  (`io-i8a8.<case>`) with a strict tolerance on output.0/1, a collapse ceiling on the deeper layers,
  and a pipeline-key census (192 i8a8 linears / 192 `quantize_rows` / no other linear kernel).
- More test gates: the mixed-codec miniature model (i4 group-scale linear → f16 add → i8
  per-channel linear, piece-split) in `gpu_memory_container_test.ts` is again checked against an
  independent CPU reference (codec decode + reference ops), not only krm vs in-memory container
  agreement, and a miswired-scale reference is asserted to fail; the Anima host glue
  (`sigmaSchedule` / `cfgEulerStep` / `denormalizeLatents` / `padSequence`) is checked bit for bit
  against all four `pipeline_ref.py` reference fixtures (`anima_host_glue_parity_test.ts`; skipped
  with a reason when the fixtures are absent); GPU tests pin the models-internal `withSession` scope
  (dispose on success and failure, observe ordering, pass-through of results and errors); CI lints
  and format-checks `tools/llm-baseline` with the export-recipes ruff settings, and `pack_int2` /
  `unpack_int2` are documented as the canonical i2 byte order (ADR 0097).
- New names on the `@karume/runtime` surface: `DEFAULT_PLAN_BACKING_BUDGET_BYTES`,
  `assertChunkBuckets`, and the types `AdmissionScenarioSpec`, `LinearGemvReduce`, `RmsNormReduce`,
  `EnqueueRead` and `SharedWeight`; `Session.exportWeight`; and the
  `SessionOptions` keys `linearGemvReduce`, `rmsNormReduce`, `fuseRmsNormAdd`,
  `fuseLinearStaticQuantize`, `packedStaticQuantize`, `linearGemvRowsThreadTarget`,
  `planBackingBudgetBytes` and `sharedWeights`, plus `GenerationContextSpec.chunkBuckets`.
- New names on the `@karume/models` surface: `GEMMA4_CHUNK_BUCKETS`, `gemma4QatRopeInputs`,
  `Gemma4QatPipeline`, and the types `Gemma4QatPipelineOptions`, `Gemma4QatFromPretrainedOptions`,
  `ComponentSource`, `FromPretrainedComponentOptions`, `SpeculationGateOptions` (the
  speculation gate's knobs under `speculative.gate`; `exploreMax` defaults to 512),
  `GenerationGateTrace`, `GenerationRunPhase` / `Gemma4RunPhase` (the `phase` passed to `onRun`)
  and `Gemma4PleResidency` (the `pleResidency` option). `speculative.policy: "always"` speculates on
  every cycle without the gate.
- New names on the `@karume/hub` surface: the types `ContainerRef`, `DocumentExpectation` and
  `ContainerBlockSource`, and `ResolveOptions.weights` (fetch a subset of a model's weights by
  name). The manifest `session` vocabulary gains four keys: `linearGemvReduce`, `fuseRmsNormAdd`,
  `fuseLinearStaticQuantize` and `packedStaticQuantize`.

### Changed

- anima distribution repositories: `NOTICE.md` and the model card now state that any rights to use
  the CircleStone Models and/or Derivatives are granted directly by CircleStone Labs LLC under the
  CircleStone Labs Non-Commercial License (license §3(a)).
- `GpuContext.beginBatch()` rejects with `GpuDeviceLostError` when the device is already lost or
  destroyed; `openContainer` rejects a `krm` whose expectation has `graph` but no `model`, and
  containers whose weight pieces are not in non-decreasing part order; `estimateGraphMemory` /
  `PreparedModel.estimate` pack intermediates within `options.maxBufferSize` when it is given.
- `opbench single` accepts every knob of the manifest `session` vocabulary (`--session
  <knob>=true|false` for booleans), records `gpu_wall_ratio` / `timing_warning` when GPU time
  contradicts the wall clock, and `opbench census` / `tools/fusion-hints` read manifests through
  `@karume/hub`; `tools/ram-peak/measure.ts` gains `--state cold|warm|local` and `--cache-dir` (a
  directory below `outputs/ram-peak/`); `tools/release/hf-upload.zsh` marks unreadable parts as `### FAILED` and exits
  non-zero; CI lints the workspace-external Python scripts and checks `deno.lock` for drift.
- Model cards: the Usage snippets declare the pipeline with `await using` (these pipelines only
  implement `Symbol.asyncDispose`); the sbv2 card analyzes text with `@hdae/yomi`, converts it
  with `toSbv2Utterance` and calls `generate(utterance, options)` (the claim that the pipeline
  fetches a dictionary is removed); the gemma4 card names each device limit once; SBV2 cards
  explain how every quant seat was rounded; the vowel-detector card states the minimum clip length.
- Export recipes: `gemma4.export_drafter` no longer accepts `--sym-max`; `embeddinggemma.export`
  fails loudly before publishing if SDPA was decomposed or the band mask is not a folded constant;
  anima export refuses `--lora` / `--num-layers` when no running target can use them.
- The opt-in `parallel-subgroup32` GEMV variant now spells its multiply-add with an explicit
  `fma()` like the parallel family (ADR 0101 addendum). Vulkan output is unchanged; on Metal the
  subgroup32 output now matches the parallel kernel bit for bit instead of the previous spelling.
  The browser benchmark server serves `/check.html`, which runs the parallel-vs-subgroup32 u32
  identity check in Chrome.
- The peak of JavaScript-side `ArrayBuffer` memory (V8 "external") while building a session from a
  container is lower (process RSS additionally includes wgpu staging and is not bounded by this): the
  runtime uploads container
  blocks one at a time and releases each as soon as `writeBuffer` returns (the WebGPU specification
  copies the bytes at call time), and hub's scan path hands out views of the held part instead of
  copies. Sources read by range (local directories, and browser blob reads by design) now peak at
  about one block plus the CPU expansion buffer regardless of part length; Hugging Face downloads
  under Deno still hold the current part, plus earlier parts until they are garbage-collected.
- Decode and prefill are substantially faster: the GEMV family covers 1 ≤ M ≤ 64 as row-block
  variants, parallel GEMV (with optional subgroup reduction) is selectable from the quant seat,
  argmax over long rows runs in two phases, top-k uses a bounded heap and top-p is linear in the
  vocabulary, and RMS+residual, RoPE, attention row-statistics+PV and linear→SRQ can be fused.
- The distributed Gemma 4 E2B defaults to the `i4-fast` quant seat, which declares parallel GEMV
  and the RMS-norm + residual fusion; the `gemma4_qat` recipe's `i4-fast` additionally declares
  the linear → SRQ fusion and packed INT8 activations (`packedStaticQuantize`) for the parallel
  GEMV path.
- Slot backing is held as an LRU set under a byte budget instead of a single slot, so changing
  shape no longer rebuilds it on every run.
- Gemma 4 prefill picks the smallest declared chunk bucket that covers the query length; the
  default bucket set is `[4, 8, 32, 64, 128, 256]`.
- Golden tolerances are two-tier: outputs are checked against Karume's own bound first and,
  where a WGSL accuracy bound is declared for that output, against the specification bound;
  exceeding only the first is recorded in `results.json` rather than failed.
- `karume` (PyPI) no longer imports torch at package import: the public names in `karume.__all__`
  resolve lazily on first access (PEP 562), so torch-free modules such as `karume.dist`,
  `karume.modelcard` and `karume.container` import in ~0.15 s instead of ~1.8 s. `__all__` and what
  each name resolves to are unchanged.
- `karume dist` takes the repository name in the model card's Usage example from the pipeline's
  declaration instead of deriving it from the `--out` directory name. The new `--repo OWNER/NAME`
  overrides the declaration (and then requires `--out`); when the models being bundled declare
  different names (e.g. the four JVNV voices of `karume-sbv2-jvnv`), `--repo` is required.

### Fixed

- The safe-softmax guard is no longer removed when scores can reach -inf via a negated +inf literal
  or an f32 overflow; `karume dist` refuses a series whose weight parts disagree with the
  descriptor's `parts[].sha256`; `tools/mtp-bench` derives the PLE budget from mirror paths with
  spaces or non-ASCII characters.
- Runtime (2026-09-24 full review, obvious fixes): `openContainer` / `openMemoryContainer` reject
  `rowAxis: 1` for `int4-sym-g` / `int2-off` / `ternary` (only `int8-sym` may declare it);
  container readers no longer resolve names such as `constructor` through `Object.prototype`;
  `OpenedContainer.asset(name).read` rejects non-integer / NaN ranges and short reads from a
  verified source; `Session.enqueueRead` rejects at admission when a graph output aliases a
  resident input and rejects an oversized batch readback before any dispatch; `Session.dispose()`
  rejects while a batch holding this session's `enqueueRead` is unsettled (call it again after
  `batch.finish()`); `Session.run` reports invalid generation arguments through the returned
  Promise instead of throwing synchronously, and symbols in numeric knobs raise `ExecutionError`
  instead of `TypeError`; `argmax` over zero outer rows with a last dimension ≥ 16384 returns an
  empty output instead of an internal error.
- Models: a failing Session dispose no longer replaces the original stage error (an
  `AggregateError` carries the stage error first); Anima prompt encoding no longer throws
  `RangeError` on very long unspaced prompts and stops tokenizing at the 512-token limit;
  `VowelDetector` rejects non-finite audio samples with `ModelInputError` before GPU execution;
  `resizeRgb8` rejects unknown filter names instead of returning a black image and
  `normalizeToNchw` rejects non-finite mean / non-positive std; Gemma tokenizer assets with unknown
  fields and PLE index assets without `storage` are rejected; `parseGemma4PipelineConfig` rejects
  `chunkLength` / `maxChunkLength` below 2 at declaration time; Gemma 4 QAT admission errors use
  the `Gemma4QatPipeline:` prefix; `decodeWav` rejects duplicated `fmt` / `data` chunks; SBV2
  phoneme errors refer to the caller's utterance.
- Exporter (`karume`): `karume verify` and the publish / migrate self-check reject optional
  provenance fields that are not non-empty strings (matching the TypeScript reader) and reject
  `ternary` payloads containing code 0; `publish_container` refuses such payloads before placing
  the container; `karume migrate --manifest` verifies every declared file against the legacy
  manifest's size / sha256 first and applies the safetensors checks to legacy PLE sidecars; f16
  rounding fails loudly on saturation even when the tensor already holds non-finite values;
  `karume dist` reports missing / mistyped `karume.json` fields as `DistError`; `awq_search_scale`
  raises `QuantizeError` when every alpha is non-finite; `assert_reader_layout` rejects the legacy
  I4 / I2 dtypes by default (`allow_legacy_dtypes=True` reads legacy shards); `karume verify`
  accepts integral float dimensions.
- Metal parity: the parallel GEMV family spells its products with explicit `fma()`, so the packed
  INT8 activation path matches the f32 path bit for bit on Metal as well.
- GEMM no longer reads past the end of an edge channel; maximum selection preserves the ordering
  and value bits of subnormals.
- Lifecycle defects in models: the generation stream's end notification and release are
  consistent, conversation history no longer shares message ownership, the PLE cache is not
  re-registered after dispose, and Irodori releases every resource on multiple failures.
- `sin` golden on Intel Arc (Mesa ANV): the output is within the WGSL accuracy bound
  (absolute 2^-11) and is now accepted under it; the resident over-limit test no longer assumes
  `maxBufferSize` is a multiple of 4.
- Batch lifecycle in runtime: a batch whose read-back fails before its fence no longer feeds
  the partial elapsed time into the submit chunk estimate; `enqueue` / `run` /
  `finishAndRead` re-check their admission after copying the caller's inputs, so a getter that
  re-enters the same Session or batch is rejected instead of reading another call's values,
  running after `dispose`, or deadlocking; `finish` rejects when the device is lost while its
  error scopes are still settling.
- The runtime README's minimal example tears the device down through `gpu.destroy()` (calling
  `device.destroy()` directly fires `onDeviceLost` as an unexpected loss).
- An i4 weight whose rows are zero-length (e.g. `[R, 0]`) now expands on the CPU path instead of
  failing with a scale-shape mismatch: the companion-scale shape `[shape[rowAxis], rowLength /
  groupSize]` comes from a single function shared by the container binder, the residency planner,
  the container-to-session path and `decodeI4`.

### Breaking

- `@karume/runtime`: `tensorBytes` is no longer exported (view `SafetensorsFile.buffer` with the
  tensor's `byteOffset` / `byteLength`); `SessionBuildStats.shardCount` / `shardWaitMs` are renamed
  to `partCount` / `supplyWaitMs`.
- `@karume/hub`: `LocalDirectoryOptions.fallback` is removed — no public value could act as a
  delegate. Map cross-repo references explicitly with `crossRepo`; an unmapped reference fails
  loudly.
- Exporter (`karume`): `IR_METADATA_KEY` moved to `karume.legacy` (used only by `karume migrate`);
  `write_model` / `verify_model` leave `karume.__all__` (the `karume.shards` / `karume.repack` modules
  go with the shard form; `verify_container` / `stored_model` / `Provenance` / `FixedQuantizedWeight`
  are the new public names); `publish_model` no longer deletes stale
  `<stem>-NNNNN-of-NNNNN.safetensors` siblings; `publish_model` / `export_to_file` raise `ValueError`
  for an output path whose suffix is not `.krm`; `dist.weight_components` returns
  `(parts, weights key)` pairs; `modelcard.from_pretrained` requires the `disposable` keyword.
- **Breaking:** the runtime's in-memory graph (`IrGraph`) now uses the merged storage vocabulary:
  `initializers[name]` is `{ storage: { codec, groupSize?, rowAxis? } }` or `{ shared: true }`,
  initializer names are the tensor keys (the exporter's FQN / `const.<hash>`), and the `tensor` /
  `storage.dtype` / `storage.scale` fields are gone, and capability diagnostics name the
  unsupported storage layout. Shared initializers
  are named after the lender's initializer.
- **Breaking:** hub reads manifest `karume/5` only (no `karume/4`); `resolveFiles` / `ResolvedFiles` /
  `WeightFiles` are replaced by `resolveSelection` / `ResolvedSelection` / `WeightContainer`, the
  `<weights>[i]` fetch-key convention and the 256 MiB shard limit are gone, and `fetchAssets` takes a
  plain `Record<string, FileRef>`. Published repositories keep working from the previously released
  packages; this main reads only repositories re-uploaded in the container format.
- **Breaking:** `from*Assets` take containers instead of safetensors — a component key maps to a
  single-form `krm` (`transformer`) or to its parts (`transformer[0]`, `transformer[1]`, …).
  Gemma's PLE lives in the `model` container: `Gemma4Assets` loses `pleIndex` / `readPleShard`, decode
  reads only the PLE rows it needs instead of whole sidecar shards, and the default PLE resident budget
  is now two blocks (about 64 MiB) instead of two shards.
- **Breaking:** container descriptors declare `assets[].length` (payload bytes; the block length is
  that rounded up to 4) — containers written by the stage-1 writer must be rewritten; `BlockSource`
  gains a required `verified` flag and `DescriptorExpectation.sha256` is a plain string.
- **Breaking:** the Gemma 4 product graph exits on the selected R rows as logits plus hidden
  state — distributions must be re-exported. `Gemma4Pipeline` prefills in buckets by default
  (`GEMMA4_CHUNK_BUCKETS` = 4, 8, 32, 64, 128, 256; `Gemma4PipelineOptions.chunkBuckets` overrides).
- **Breaking:** the Gemma 4 drafter's calling convention was aligned with the upstream layout and
  its goldens re-baked.
- **Breaking:** speculation stops enumerating acceptances at a stop token, and reports what was
  handed to the caller as `GenerationSpeculation.delivered`.
- **Breaking:** input-caused failures that used to throw `RangeError` now throw
  `ModelInputError` — the seed range, sampler settings, image and audio sizes, and WAV sample
  rate / sample values. Code branching on `instanceof RangeError` for these has to switch to
  `ModelInputError`; plain `catch` is unaffected, since `ModelInputError` extends `Error`.
  Branching on `err.name === "RangeError"` breaks the same way: the name is now
  `"ModelInputError"`.
- **Breaking:** the safetensors distribution form is gone from the runtime (ADR 0108 §18):
  `openModel`, `KarumeModel`, `ContainerError`, `createSession(gpu, model)`, `prepareModel`,
  `createSessionFromShards`, `ModelShard`, `PreparedModel.createSession` and
  `estimateSessionMemory` are removed, and IR v1 JSON (`version: 1` with `tensor` / `storage`
  initializers) is no longer parsed. Open a `krm` with `openContainer` or build one in memory with
  `openMemoryContainer`, then `prepareContainer` → `estimate()` → `createContainerSession()`;
  estimate a graph you already hold with `estimateGraphMemory`. Capability shortfalls throw
  `RuntimeSupportError`; descriptor, binding and supply violations throw `ContainerFormatError`.
  `parseSafetensors` stays for plain safetensors assets, but the packed `I4` dialect dtype is
  rejected (`SafetensorsDtype` is a subset of the official set).
- **Breaking:** hub's shard streaming face is gone: `streamAssets`, `StreamedAsset`,
  `StreamAssetsOptions` and `DirectoryAdapter.readFileInto` are removed
  (`fetchAssets`, `prefetchAssets`, `openAsset` and `openContainerSource` remain).
- **Breaking:** exporter: `karume repack` is removed and `karume verify` checks containers only;
  `publish_model` / `export_to_file` require `provenance` and `graph_name` (the graph name must equal
  the manifest `weights` key — `karume dist` refuses otherwise), `WeightFiles.extras` is gone, and
  `tools/llm-speed` profiles distributions only.
- **Breaking:** `parseSafetensors` no longer takes a second `byteLength` argument; the whole
  `ArrayBuffer` is treated as the file, so trailing bytes past the data section are rejected as
  unused space. Callers that read a file into a larger reusable buffer must pass a tight
  `ArrayBuffer` (e.g. `buffer.slice(0, length)`).

## [0.12.0] - 2026-09-06

### Changed

- Long-context Gemma 4 is faster: `lm_head` (INT8, M=1) moved from the GEMM skeleton to the GEMV
  family (×5.0 on its own, decode GPU −21…24%), QK gained a D-parallel reduction variant behind
  the opt-in seat `stateAttentionReduce: "parallel"` (decode wall at P=16K −9…15%), and prefill
  plans (M ≥ 16) take a tiled GEMM-skeleton path by default (prefill wall at P=16K −64%). Token
  streams and goldens are unchanged; intermediate values of `Gemma4Pipeline` prefill differ from
  0.11.0.
- `fromPretrained` hub options — `onRetry` among them — are passed through uniformly for all
  eight model families.

### Added

- `evictCachedAssets` gained `CacheInventoryOptions.protect` and reports `EvictedAssets.alsoEvicted`.

### Fixed

- `evictCachedAssets` no longer keeps a sibling seat alive when it holds exactly the same
  reference set as the seat being evicted.
- BiRefNet's `fromPretrained` points at `BIREFNET_SOURCES` when no source is given, and the
  documented maximum binding size for BiRefNet was corrected.

## [0.11.0] - 2026-09-06

### Added

- Cache maintenance for hub: `listCachedAssets` lists what is cached and `evictCachedAssets`
  deletes by selection, with reference counting scoped to a single manifest.
- `LoadManifestOptions.onRetry` reports the fetch layer's retries (`RetryDiagnostic`).

### Changed

- hub depends on `@hdae/fetch-cache` ^0.7.0, which retries 429 / 503 responses following
  `Retry-After` (five attempts by default).

### Breaking

- **Breaking:** exceeding the receive limit on the Hugging Face source now throws `HubFetchError`
  (with the fetch layer's error as `cause`) instead of `IntegrityError`, and the 1 MiB limit on
  `karume.json` is applied after the whole body is received rather than from `content-length`.

## [0.10.0] - 2026-09-05

### Added

- BiRefNet HR and Lucida distributions, published as one repository per family with the model name
  carrying the resolution (`1024` by default, `2048` also available), reachable through the new
  `BIREFNET_SOURCES` table. The source tables now cover 7 families in 10 entries.

### Changed

- Intermediate GPU buffers are placed by static liveness packing with a preflight against the
  device's limits; the size-bucketed pool is retired. BiRefNet 1024² intermediates drop from
  6,283 MiB to 749 MiB, and 2048² becomes possible at ≈4.1 GiB total.
- The BiRefNet decoder tail applies the 1×1 convolution before the bilinear upsample, which
  removes a `cat`; the 1024² and 2048² goldens were re-baked.
- Several entry points reject more without accepting less: the four runtime execution knobs check
  their spelling, the estimate entry range-checks its arguments, family-argument and manifest
  checks moved to the call site, and the exporter rejects a distribution plan that places a
  generated payload under `weights`.

## [0.9.0] - 2026-09-04

### Added

- SigLIP 2 (base and so400m in one repository, base by default) and Depth Anything V2
  distributions. The source tables cover 6 families in 8 entries.
- `tools/opbench` gained `single` / `graph` / `torch` sub-commands and `tools/fusion-hints` gained
  `inductor`, for per-op measurement and fusion discovery against a reference compiler.

### Breaking

- **Breaking:** the per-repository pin constants `*_CURRENT` are replaced by per-family tables
  `<FAMILY>_SOURCES`, which map a source key to a repository, model and revision.
- **Breaking:** the Gemma 4 distribution repository was renamed, and repository naming,
  co-habitation of several models in one repository, and LICENSE / NOTICE bundling now follow one
  rule for every family.

## [0.8.0] - 2026-09-03

### Added

- Text generation for Gemma 4: the generation API surface, tokenizer, detokenizer and chat
  template, `Gemma4Pipeline`, `Gemma4ChatSession` with an injectable overflow policy (oldest turns
  dropped by default), a prefill progress hook, and an interactive chat example.
- `DistributionSource` — a local mirror can be read directly and cross-repository references are
  declared explicitly; `localDirectory` and the `@karume/hub/deno` entry point.
- Memory admission: the hard limit on a single buffer is checked deterministically before
  allocation, load reuses one staging buffer, and the Hugging Face path writes `into` a caller's
  buffer.
- Irodori v4.1-small, the split of the anima distribution into an official and an
  additionally-trained repository, and an intake command for single-file Civitai models.

### Breaking

- **Breaking:** shard specification v2 and v3 — graph-only shards, a single size limit of 256 MiB
  measured as file length, and tensors split into row-range pieces that are written into one
  parent GPU buffer at an offset. All distributions were re-baked with every tensor bit-identical.
- **Breaking:** Gemma 4 RoPE tables left the distribution: cosine and sine are supplied by the
  host, `capacity` and `chunkLength` became runtime knobs, and `position_ids` is gone.
- **Breaking:** `generateGreedy` left the public surface, `ANIMA_TURBO_CURRENT` folded into
  `ANIMA_CURRENT`, PLE residency is counted in bytes (`maxResidentPleBytes`), and anima's VAE
  tiling dropped its divisibility constraint, restoring eight accepted resolutions.

### Fixed

- NaN preservation is unified across the softmax family (`nan_max`) and the empty-row guard was
  ported into fused attention; strict canaries cover saturation ranges; `DEFAULT_TOLERANCE` is
  retired in favour of per-op measured tolerances and a bit-identity gate.

## [0.7.0] - 2026-08-29

### Added

- `prepareModel → estimate → createSession` as an explicit two-stage boundary, with
  `ResidentWeight` as a discriminated union and `planWeightResidency` as a pure planner.
- hub `prefetchAssets`, so a load can fetch every weight shard before execution starts.
- Cross-repository references extended to split components, with one reference per shard.

### Breaking

- **Breaking:** the exporter splits components larger than 1 GiB into deterministic shards, and
  all seven pipelines load graph-first through a shard-sequential surface. A 3.9 GB f16 model now
  loads in browsers that cap a single `ArrayBuffer`, which was previously impossible.
- **Breaking:** the estimator is redesigned as `AdmissionReport`, which reports prefill and decode
  scenarios separately and includes `peakAccountedBytes`.
- **Breaking:** the shard-sequential surface carries real asset ids, so a failure is attributed to
  the asset that caused it.
- **Breaking:** hub follows fetch-cache 0.5.0 — verification moves to the fetch layer,
  `AssetPhase` loses `verifying`, and `clearHubCache` changes what it clears.

## [0.6.0] - 2026-08-25

### Breaking

- **Breaking:** SBV2 input is layered in two — `Sbv2Phrases` → `toSbv2Utterance` →
  `Sbv2Utterance`, which `generate` takes as its first argument. The injection and dictionary
  seats are gone.

### Removed

- The `@hdae/yomi` dependency: the published dependency graph drops from four packages to
  `@karume/hub` and `@karume/runtime` only. Text analysis now happens in the caller, which is free
  to use any analyser.

Distributions, manifests and pins are unchanged; the WAV gate's three sha256 values are identical
across the change.

## [0.5.1] - 2026-08-25

### Changed

- anima ships with the Euler sampler as its distributed default again; DPM++ 2M stays selectable
  through `AnimaGenerateRequest.sampler`. Weights are byte-identical to 0.5.0 (verified by sha256
  over every file); the two anima pins point at the re-baked revisions.

## [0.5.0] - 2026-08-24

### Added

- A `scheduler.type` seat for anima with the DPM++ 2M sampler, family-independent in the runtime.
- An `AbortSignal` for Irodori construction.

### Breaking

- **Breaking:** manifest format `karume/4` — presentation fields, `requiredLimits`, and cross-repo
  component references. Quant seat names were renamed project-wide, and the `linearCompute` /
  `attentionCompute` value `"i8a8"` became `"a8"`.
- **Breaking:** `fromPretrained` requires `ref`. The verified revisions are published as `*_CURRENT`
  pin constants, and an implicit `main` warns.
- **Breaking:** anima's accepted resolutions narrowed to eight, and the two i4 seats of anima base
  are excluded from the distribution.

### Fixed

- The estimator reproduces reshape and identity-expand aliasing instead of counting the alias as a
  separate allocation.

Four distribution repositories were re-uploaded for this release.

## [0.4.3] - 2026-08-24

### Added

- An `AbortSignal` for anima construction, `approximatePreview` for an RGB preview of a latent,
  `animaLatents()` as a copy-returning accessor for the latent normalization constants, and
  per-file progress in hub's `AssetProgress`.
- A w4 seat for Irodori, whose i4 series is baked from the shipped bytes with adaLN rows kept at
  i8.

### Breaking

- **Breaking:** anima's accepted set gained a condition on the number of VAE tiles.

### Fixed

- Import safety: WebGPU globals are no longer read at module scope, so importing the runtime is
  safe where WebGPU is absent.
- Contract gates in the runtime: empty IR names, the number of scale axes, f32 rounding of `eps`,
  rejection of i4 for convolution inputs, and the device state required to accept a resident
  tensor.
- hub passes aborts through on the cache path, keeps `loaded` consistent, and self-heals a
  manifest; models wrap input errors in their family's error type, reject non-finite
  vowel-detector logits with coordinates, and make an anima abort take effect at stage boundaries.

## [0.4.2] - 2026-08-22

### Added

- An entry point that rebuilds a single Civitai file into a diffusers layout before export.

### Changed

- anima's default source pin moves to a revision that contains the i4 seats.

### Breaking

- **Breaking:** anima's distribution recipe is per-model and the pipeline splits in two, and model
  names now carry the upstream version.

### Fixed

- Overlay validation failures are wrapped in `Sbv2InputError`; recipes no longer import
  group-level dependencies at module scope.

## [0.4.1] - 2026-08-21

### Added

- anima's i4 series is baked with GPTQ calibration, using a calibration corpus kept separate from
  the evaluation inputs.

### Changed

- SBV2's injection seat was re-tuned after feedback from a consuming application.

### Breaking

- **Breaking:** linear's integer dot-product path accepts i4-resident weights (w4a8), which
  changes the output bits for `linearCompute: "i8a8"` combined with i4 residency. No published
  manifest declared that combination, which is why the change shipped in a patch release.

## [0.4.0] - 2026-08-21

### Added

- Calibrated rounding in the exporter core (`quant_calib`, GPTQ and AWQ), applied to the DeBERTa,
  Irodori and anima i4 series.
- i4 storage and execution for embeddings and for `conv1d(groups == 1)`.
- A tone injection seat for SBV2: an overlay dictionary, `given_tone`, and `analyzeProsody`.
- Default source pins in models — the commit SHAs of the three published repositories are baked
  in, which makes `ref` optional.
- LICENSE and NOTICE files bundled into the anima distribution repository.

### Changed

- SBV2's default distributed quant is `w8-bert4`.

### Breaking

- **Breaking:** manifest format `karume/3` — each dtype entry carries a shard field.

### Fixed

- A batch self-deadlock and a create/dispose race are rejected as exceptions instead of hanging or
  corrupting state; argmax and topk gained fault-injection gates.

## [0.3.0] - 2026-08-16

### Added

- `onEvent` generation events for the anima and Irodori pipelines.

### Changed

- The exporter is split into a general-purpose core, published as `karume`, and per-model recipes
  that live outside the wheel in a shared uv workspace. A boundary test fails if the core reaches
  back into a recipe.

### Fixed

- A large review wave: session mapping is one path with gates on outputs, order, values and ids;
  surplus tensors in a container are rejected; `deform`'s NaN constant expression became a
  parameter; batch leases and residency lifetime are gated; u32 range checks are unified inside
  codegen.

### Removed

- 81 exports that nothing used.

## [0.2.2] - 2026-08-10

### Changed

- The f32 / f16 GEMM skeleton's tile geometry is a parameter and defaults to the measured best
  (f16 ×1.28, f32 ×1.15, bit-identical output).

## [0.2.1] - 2026-08-10

### Added

- `onRunDiagnostics`, an observation seat for `Session.run` diagnostics, on both pipelines.

### Changed

- The i8a8 GEMM family's tile geometry is a parameter and defaults to the measured best
  (DiT ×1.23); i8a8 attention accumulators are statically unrolled (QK ×1.37, PV ×1.35); adaLN
  fusion folds four nodes into one dispatch.

## [0.2.0] - 2026-08-09

### Added

- SBV2 text-to-speech: the pipeline in `@karume/models`, and exporter support for building and
  carding an SBV2 distribution.
- A fusion pass that folds RoPE, SiLU and upsample2x into single dispatches.

### Breaking

- **Breaking:** manifest format `karume/2` — model and quant become two independent axes, and
  `dist` emits v2 and takes `--model` to assemble a family.
- **Breaking:** a distribution layout is always an independent copy; hard links are gone. Default
  repository names carry the `karume-` prefix.

### Fixed

- A silent wrong-value bug on Metal: shared B-tile component writes are static.
- Error scopes report the underlying out-of-memory error rather than the first validation error;
  staging buffers are released by submitting after the weight upload.

## [0.1.0] - 2026-08-05

### Added

- First release. `@karume/runtime` executes IR v1 graphs on WebGPU, `@karume/hub` resolves a
  manifest and fetches and caches its assets, `@karume/models` ships `AnimaPipeline` and the
  shared image layer, and the `karume` exporter turns a `torch.export` program into IR v1 with
  `export`, `dist` and `verify` sub-commands.
- A strict safetensors reader on the runtime's public surface, `clearHubCache`, `caches` and
  `fetch` injection for `fromPretrained`, and `Symbol.dispose` support on `AnimaPipeline`.
- Model cards are generated from the manifest when a distribution is assembled.

[Unreleased]: https://github.com/hdae/karume/compare/v0.25.0...HEAD
[0.25.0]: https://github.com/hdae/karume/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/hdae/karume/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/hdae/karume/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/hdae/karume/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/hdae/karume/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/hdae/karume/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/hdae/karume/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/hdae/karume/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/hdae/karume/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/hdae/karume/compare/v0.15.1...v0.16.0
[0.15.1]: https://github.com/hdae/karume/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/hdae/karume/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/hdae/karume/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/hdae/karume/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/hdae/karume/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/hdae/karume/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/hdae/karume/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/hdae/karume/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/hdae/karume/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/hdae/karume/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/hdae/karume/compare/v0.5.1...v0.6.0
[0.5.1]: https://github.com/hdae/karume/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/hdae/karume/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/hdae/karume/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/hdae/karume/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/hdae/karume/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/hdae/karume/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/hdae/karume/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/hdae/karume/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/hdae/karume/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/hdae/karume/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/hdae/karume/releases/tag/v0.1.0
