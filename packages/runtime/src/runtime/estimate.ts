/**
 * Memory demand estimator (ADR 0070 decision 5) — a pure function that never touches the GPU and
 * reports the "demand side" bytes by category.
 *
 * MUST: **no comparison with the free side**. WebGPU exposes neither total nor free VRAM, so the
 * moment it became a comparison it would be "guessing where no budget is available" (ADR 0070
 * decision 5 — the same precedent as llama.cpp's exclusion of 0/0 devices). This returns numbers
 * only and makes no go / no-go decision at all.
 * MUST: the estimate is **not an absolute guarantee**. {@link AdmissionReport.unaccounted} admits in
 * its format what is not accounted for, and the real **final check remains the out-of-memory
 * errorScope** (the `pushFailureScopes` pair in src/gpu/error-scope.ts) — the estimator is an
 * advance diagnostic for Session construction / `createGenerationContext` and does not stop
 * execution when exceeded.
 *
 * The report has two levels, **resident + scenarios** (a refinement of ADR 0070 decision 5). What
 * the Session holds over its lifetime (weights, state slots) is the single
 * {@link AdmissionReport.resident} group, and what changes per run shape (prefill / decode) is
 * listed in {@link AdmissionReport.scenarios} as **separate computations**. Folding them into one
 * number would either push a peak of intermediates that only the prefill shape produces onto a
 * caller that only runs decode, or conversely let prefill pass on decode's numbers.
 * Shapes that are neither of the two (the verify run of speculative decoding — ADR 0096) are added
 * by the caller through {@link AdmissionScenarioSpec} **to the same computation path** (the caller
 * never rebuilds the formulas).
 *
 * Correspondence with the measurements ({@link SessionDiagnostics}):
 * - {@link AdmissionReport.resident}`.weights.compressedBytes` ↔ `storage.residentCompressedBytes`
 * - {@link AdmissionReport.resident}`.weights.expandedBytes` ↔ `storage.hostExpandedBytes`
 * - {@link AdmissionReport.resident}`.weights.uncompressedBytes` — no corresponding diagnostic
 *   field (the `storage` diagnostics of ADR 0006 count only low-precision storage. The measured
 *   total is observable only through `weights.allocatedBytes`, which includes params)
 * - {@link AdmissionReport.resident}`.stateBytes` ↔ `stateBacking.residentBytes` (with one context)
 * - {@link AdmissionScenario.workspaceBytes} ↔ `planBacking.residentBytes` /
 *   `lastRun.peakTransientBytes` (of a run executed in that scenario's shape — the diagnostic
 *   `residentBytes` is **the sum over all kept backings**, so it corresponds only for a Session that
 *   ran one shape or when `retainedCount === 1`. Budgeted keeping is ADR 0095 decision 1)
 *
 * MUST: take both the classification and the formulas **from the same sources as the
 * implementation** (the weights' residency class and declared bytes from the pure planner in
 * weight-residency.ts, alignment and size classes from `toSizeClass`, the state's bytes per element
 * and the logical-length uniform from the constants in generation-context.ts, the axis that carries
 * the physical chunk rows `M` from the op contracts in ops/shapes.ts). Rewriting the formulas here
 * would let the estimator keep claiming a different number, with no exception or warning, against
 * an implementation fixed on one side only.
 */

import { parseDim, solveDim } from "../format/dims.ts";
import type { IrDim, IrGraph } from "../format/ir.ts";
import { toSizeClass } from "../gpu/arena.ts";
import {
  parseStorageRoles,
  pipelineKeyConflict,
  type StorageRoles,
} from "../gpu/pipeline-cache.ts";
import {
  attentionBand,
  groupNormAttrs,
  numel,
  RUNTIME_SUPPORT,
  stateReadonly,
  stateWindow,
  topkK,
  WEIGHT_SLOTS,
} from "../ops.ts";
import { DEFAULT_GEOMETRY_PROFILE } from "../kernels/geometry-profile.ts";
import { groupNormLayout, groupNormTempBytes } from "../kernels/group-norm.ts";
import { type LinearProgram, linearChoiceHoldsTemps, linearProgramFor } from "./linear-program.ts";
import { type LinearKnobs, linearKnobsOf, resolveLinearStrategy } from "./linear-strategies.ts";
import { assertRuntimeSupport } from "../ops/support.ts";
import {
  type AttentionTokenMajor,
  type ExecStep,
  type ExternalRuleName,
  type FusedStep,
  type FusionRuleName,
  isExternalRuleName,
  planFusions,
  rowBlockLimit,
  ruleFailure,
  sessionFusionRules,
} from "./fusion.ts";
import {
  assertExternalOutputWritten,
  assertExternalWrites,
  type FusedStepLayout,
  fusedStepLayout,
  type OutputBookkeeping,
  stepOutputs,
  stepReleases,
} from "./fused-step-layout.ts";
import {
  allowedChunkRows,
  assertChunkBuckets,
  assertChunkLength,
  assertSlotWithinLimits,
  LENGTHS_BYTES,
  resolveBindings,
  resolveSlotShape,
  type SlotLimits,
  slidingSlotWindows,
  stateSlotBytes,
} from "./generation-context.ts";
import {
  assertGenerationBindings,
  countUses,
  describeInputValue,
  ExecutionError,
  type NodePlan,
  planGraph,
  statesOnlySymbols,
  type SymbolBindings,
  validateGraphContracts,
} from "./plan.ts";
import {
  CORE_TRANSIENT_LIMITS,
  planTransients,
  type TransientDispatchSpec,
  type TransientOutputSpec,
  type TransientRef,
  type TransientStepSpec,
  type TransientTempSpec,
} from "./transient-plan.ts";
import {
  DEFAULT_PLAN_BACKING_BUDGET_BYTES,
  DISABLED_FUSION_RULES,
  type GenerationContextSpec,
  LINEAR_SPLIT_K,
  REORDER_STRATEGIES,
  type ROW_BLOCK_SPLIT,
  type SessionOptions,
  type StateAttentionReduce,
} from "./session-types.ts";
import {
  argmaxSplitGroups,
  argmaxSplitPartialBytes,
  topkOneSplitGroups,
} from "../kernels/argmax.ts";
import { assertChunkRowsAllowed, assertTempBoundInLiveRange } from "./recipe.ts";
import {
  planStateAttention,
  type StateAttentionBlock,
  stateFusesStatsPv,
} from "./state-attention-plan.ts";
import {
  type AttentionDeviceFacts,
  attentionRoute,
  type AttentionSeats,
  UNREAD_ATTENTION_DEVICE,
} from "./attention-route.ts";
import {
  attentionHeadMajorCopies,
  attentionHeadMajorShapes,
  attentionI8a8TempBytes,
  attentionScoreElementBytes,
  fusedAttentionViolation,
  planAttentionBlocks,
  planAttentionOnlineWindows,
  stateAttentionVariantViolation,
} from "./recipe-builders/attention.ts";
import { executionKnobDefaults, sessionOptionsViolation } from "./session-options-check.ts";
import {
  plannedResidentWeights,
  type SessionFusionFacts,
  sessionFusionContext,
  type SessionFusionOptions,
  sessionFusionKnobs,
  sharedOrPooledWeights,
} from "./session-fusion-context.ts";
import { stateSliding } from "../kernels/state-attention.ts";
import { slotStateStorage, type StateStorage } from "../kernels/state-storage.ts";
import { planWeightBuffers, type WeightResidency } from "./weight-residency.ts";
import { planExpertGraph } from "./expert-plan.ts";

/**
 * The **reserved-name** scenarios. An estimate without `generation` has the single `"run"`; with it,
 * the two execution shapes of ADR 0066 decision 4 (`"prefill"` / `"decode"`). Callers cannot use
 * these three for {@link AdmissionScenarioSpec.name}.
 */
export type AdmissionScenarioName = "run" | "prefill" | "decode";

/**
 * The spec of an extra scenario added by the caller ({@link EstimateOptions}`.generation.scenarios`).
 *
 * An entry point that adds one more computation on **the same computation path** as the existing two
 * shapes (prefill / decode), with only the physical chunk rows replaced. It exists so that callers
 * can get the demand of a shape that is neither of the two shapes of ADR 0066 decision 4 — like the
 * verify run of speculative decoding (`queryLength = k+1` rows in one pass — ADR 0096) — without
 * rebuilding the formulas.
 */
export type AdmissionScenarioSpec = {
  /**
   * The name in the report. A duplicate of a reserved name (the three of
   * {@link AdmissionScenarioName}) or of another extra name in the same list fails loudly (no form
   * where a caller looking up by name silently sees only the first).
   */
  readonly name: string;
  /**
   * The physical chunk rows `M` of this shape. An integer in `1..generation.chunkLength` (outside
   * fails loudly — no claiming a row count outside the `queryLength ≤ chunkLength` contract), and
   * also one of the row counts the context allows (1, `generation.chunkBuckets`,
   * `generation.chunkLength`; outside is a shape the run rejects, so it fails loudly too).
   */
  readonly chunkLength: number;
  /**
   * **Overrides** of graph-input symbolic dimensions (laid over a copy of `options.bindings`). If
   * omitted, `options.bindings` as is. The range and binding-point checks are the same as for the
   * existing two shapes (states-only symbols and symbols of the physical chunk rows are not
   * accepted).
   */
  readonly bindings?: SymbolBindings;
};

/**
 * The bytes needed by one run shape (one element of {@link AdmissionReport.scenarios}).
 *
 * Only **what changes with the run shape** goes here — weights and state slots do not depend on the
 * shape, so they are on the {@link AdmissionReport.resident} side.
 */
export type AdmissionScenario = {
  /**
   * A reserved name ({@link AdmissionScenarioName}) or an {@link AdmissionScenarioSpec.name} added
   * by the caller.
   */
  readonly name: string;
  /** Graph input buffers + output readback staging (exact). */
  readonly ioBytes: number;
  /**
   * The bytes needed by the transient slot table = the demand side of the prepared backing.
   *
   * Walks **the step list of the same fusion plan as execution** (`planFusions` under the
   * Session's own fusion context — the knobs, rules and weight facts of {@link EstimateOptions}), in
   * the order execution turns it into recipes, builds slot live ranges with the same allocation
   * rules as the execution phase (use counts from `countUses`; graph outputs are pinned and never
   * released; outputs that alias are not allocated and use the input's backing under another name),
   * and sums the regions assigned by the same placement function as the execution phase (placement
   * by live ranges and offsets — ADR 0093). **Every fused step is counted in its post-fusion form**,
   * for built-in and external rules alike (ADR 0148): its single output and the temporaries its rule
   * declares, with the same schedule and the same per-binding reads and writes as execution
   * (fused-step-layout.ts and the kernels' WGSL storage declarations), so an intermediate a fusion
   * folds away is not counted — row-block attention (ADR 0060) as one row block's temporaries plus
   * the output, not the full width of the scores (ADR 0093 addendum of 2026-10-10). **So are the node
   * steps that absorb their neighbours**: a producer folded into an i8a8 linear's step ①
   * (perf-ledger F-4) and the permutes a fused attention absorbs (perf-ledger F-3 A4 / F-8) have no
   * output, as in execution. **The in-node temporaries of states-form attention (scores S and row
   * statistics) are included** — in capacity-bound graphs they dominate the intermediates (formula:
   * {@link stateAttentionTemps}) — and so are those of the fused attention op, the i8a8 linear
   * (with {@link EstimateOptions.linearCompute} `"a8"`), group_norm and the two-phase argmax / topk.
   * The node temporaries still not counted are named in {@link AdmissionReport.unaccounted}.
   * NOTE: a plain node is planned as one dispatch that reads its inputs and writes its outputs (the
   * placement keeps a value read and a value written by one dispatch in separate regions), so a
   * node whose kernels bind narrower sets can be placed differently from execution.
   */
  readonly workspaceBytes: number;
};

/**
 * The report of needed bytes (returned by {@link estimateGraphMemory} / `PreparedModel.estimate`).
 */
export type AdmissionReport = {
  /** What the Session holds for its lifetime, regardless of the run shape. */
  readonly resident: {
    readonly weights: {
      /**
       * Bytes of weights GPU-resident in compressed form + companion scales (including alignment
       * padding — exact). Corresponds exactly to the diagnostic `storage.residentCompressedBytes`
       * (the only difference is the 4-byte floor of zero-element tensors — the diagnostic counts
       * the real bytes without the floor).
       */
      readonly compressedBytes: number;
      /**
       * Bytes of weights resident in uncompressed storage (f32 / i32) (exact).
       *
       * MUST: keep it in a field separate from compressed / expanded — the diagnostic `storage`
       * counts only low-precision storage (ADR 0006), so mixing this into `compressedBytes` would
       * silently break "exact agreement with the diagnostics" on models with f32 weights.
       */
      readonly uncompressedBytes: number;
      /**
       * Bytes after expansion of ineligible weights that are expanded to f32 at load and kept
       * resident (exact).
       */
      readonly expandedBytes: number;
      /** The sum of the three fields above. */
      readonly totalBytes: number;
    };
    /**
     * State slots + logical-length uniform of one `GenerationContext` (exact).
     *
     * NOTE: 0 when `options.generation` is omitted. For a graph with non-empty `graph.states`, the
     * plan of {@link AdmissionScenario.workspaceBytes} requires the slots' resolved shapes, so it
     * cannot be estimated without generation at all and fails loudly (there is no window that
     * silently returns 0).
     */
    readonly stateBytes: number;
  };
  /**
   * The bytes needed per run shape (one element or more — names as in
   * {@link AdmissionScenarioName}). When the caller passes
   * {@link EstimateOptions}`.generation.scenarios`, they follow the existing two shapes in
   * declaration order.
   */
  readonly scenarios: readonly AdmissionScenario[];
  /**
   * The slot-backing keep budget this estimate used ({@link EstimateOptions.planBackingBudgetBytes}
   * — `DEFAULT_PLAN_BACKING_BUDGET_BYTES` when omitted). Reported so that one term of
   * {@link AdmissionReport.peakAccountedBytes} can be read directly (callers need not rebuild the
   * same number).
   */
  readonly planBackingBudgetBytes: number;
  /**
   * Extra accounting for auxiliary Sessions and resident inputs / outputs. It does not overlap the
   * resident / scenarios breakdown. Omitted means 0. The runtime's single-Session estimate omits
   * it; models add it when they hold auxiliary resources.
   * DECIDED: docs/decisions/0070-shard-loading-admission.md#auxiliary-resource-breakdown-2026-09-12
   */
  readonly auxiliaryBytes?: number;
  /**
   * Resident total + **the bound of the kept set** + auxiliary resources (=
   * `resident.weights.totalBytes + resident.stateBytes + max(planBackingBudgetBytes, max(ioBytes +
   * workspaceBytes)) + (auxiliaryBytes ?? 0)` — the inner max is over all scenarios and bucket
   * shapes).
   *
   * A field that claims **"the peak of what is accounted for", not a guaranteed upper bound** (hence
   * the name). The scenario side is added as `max(budget, largest scenario)` rather than a sum
   * because the Session's kept set of slot backings **never exceeds that amount** (ADR 0095
   * decisions 1 / 4): a hit run with a new signature retires the oldest until "kept + new ≤ budget"
   * before allocating, and a single new backing that alone exceeds the budget retires every kept one
   * and is kept alone (`Session.#evictBackingsFor` in the executor). This is accounted separately
   * from the plans (`PreparedPlan`), which stay in an LRU of up to `PREPARED_PLAN_CAPACITY`.
   *
   * "The largest scenario" is the maximum over all of {@link AdmissionReport.scenarios} **including
   * the extra scenarios** (if only those escaped the accounting, the peak would be too low when the
   * verify shape is the largest), together with the same computation for each physical row count of
   * `generation.chunkBuckets` (the bucket shapes). Bucket shapes are not listed in
   * {@link AdmissionReport.scenarios} (the public list stays prefill / decode plus the extra
   * scenarios). The largest-M prefill shape is not used as the representative because the equal
   * split into row blocks creates, at the boundary of the block count, "a shape with fewer rows has
   * larger temporaries", so the intermediates are not monotonic in M.
   * When bucket shapes are kept at the same time as other shapes within the budget, the budget term
   * bounds them from above (it errs on the large side — the semantics of "the peak of what is
   * accounted for" stay). The budget counts each backing's regions + the input buffers it owns
   * (the diagnostics' `residentBytes + inputBytes`).
   */
  readonly peakAccountedBytes: number;
  /**
   * What is not accounted for (the field whose format admits that the estimate is not an absolute
   * guarantee — ADR 0070 decision 5).
   */
  readonly unaccounted: readonly string[];
};

/**
 * The options of one estimate.
 *
 * The fields that mirror {@link SessionOptions} take their types from it, so one options object can
 * be given to both (a field the estimate does not read, such as `sharedWeights`, is ignored here).
 * Every option the fusion pass reads is among them (`SessionFusionOptions` in
 * session-fusion-context.ts — a knob added there fails to compile until this type takes it with the
 * Session's type: {@link MirrorsSessionFusionOptions}), except the test-only `ROW_BLOCK_SPLIT`: the
 * estimate claims only the default row-block split. The other fields are the estimate's own (the
 * device limits and facts, the bindings and the generation scenarios).
 */
export type EstimateOptions = {
  /**
   * The same numeric requirement as the Session (`SessionOptions.numerics`). When omitted, the
   * reference kernels are estimated.
   */
  readonly numerics?: SessionOptions["numerics"];
  /** Private: the same adapter-dependent strategies as the Session ({@link REORDER_STRATEGIES}). */
  readonly [REORDER_STRATEGIES]?: SessionOptions[typeof REORDER_STRATEGIES];
  /**
   * Private: the split-K GEMM, which the Session takes under the same key ({@link LINEAR_SPLIT_K}).
   * A linear that takes it counts its partial sums (`slices × m × n` f32) as a node temporary
   * between its two dispatches.
   */
  readonly [LINEAR_SPLIT_K]?: SessionOptions[typeof LINEAR_SPLIT_K];
  /**
   * Values of symbolic dimensions (the graph-input side — the same bindings passed to a run).
   * States-only symbols (capacity) and the symbols of the physical chunk rows `M` are both decided
   * on the {@link EstimateOptions.generation} side, so they are not accepted here (the former from
   * `generation.bindings`, the latter from `generation.chunkLength`).
   */
  readonly bindings?: SymbolBindings;
  /**
   * The spec of the `GenerationContext` to estimate (when omitted, no state is counted).
   *
   * `scenarios` is a list of shapes counted **in addition to** the two shapes of ADR 0066 decision 4
   * ({@link AdmissionScenarioSpec}) — an estimate-only field that has no effect at all on the
   * `GenerationContext`'s shape; the resident side (state slots) is the same for every shape and
   * does not move.
   */
  readonly generation?: GenerationContextSpec & {
    readonly scenarios?: readonly AdmissionScenarioSpec[];
  };
  /**
   * The granted value of `maxStorageBufferBindingSize` (`GPUDevice.limits` / `readAdapterLimits`).
   *
   * Used in three places. ① The row-block count of the in-node temporaries of states-form attention
   * — only **one row block's** temporaries are live at a time, and the count is decided by this
   * limit alone ({@link planStateAttention} — a pure function of the device's granted limit and the
   * bindings, because ADR 0022 bans run-time autotuning). ② The binding limit of intermediate
   * placement for every graph — used for the row-block count of row-block attention and for the
   * limit check of actual slot sizes (packed with the same granted value as the execution phase —
   * ADR 0093 decisions 4 / 5). For ②, the WebGPU core default is used when unspecified, except
   * that the row-block count of row-block attention follows ③'s rule
   * ({@link assertRowBlockWindowCount}).
   * ③ The row-block count of the in-node temporaries of fused attention ops (no states field — ADR
   * 0124 decision 7). When unspecified, only shapes whose count is the same on every device are
   * counted — shapes that fit in one block under the WebGPU core default (128 MiB; a device's
   * granted value is always at least this), and shapes whose `attentionRowBlockMaxBytes` is at most
   * the core default (the limit is then the budget itself on every device). Anything else fails
   * loudly ({@link fusedAttentionBlocks}).
   *
   * MUST: **required** for graphs with states-form attention ({@link stateAttentionTemps} fails
   * loudly). Also required for fused attention ops and row-block attention windows whose count
   * depends on the binding limit (③).
   * Filling a default would make the estimator alone claim a count that no device actually has.
   * **The range (a positive safe integer) is checked at the entry regardless of the graph's shape**
   * (if an invalid value passed silently only for shapes that do not read ①, the location of the
   * range check would be invisible to the caller).
   */
  readonly maxStorageBufferBindingSize?: number;
  /**
   * The granted value of `maxBufferSize` (`GPUDevice.limits` / `readAdapterLimits`).
   *
   * Used for the per-slot limit check of state slots (**paired** with `maxStorageBufferBindingSize`
   * — the real construction checks both: ADR 0066 addendum 5) and for the region limit of
   * intermediate packing (packed with the same granted value as the execution phase — ADR 0093
   * decision 4). The latter can move `workspaceBytes` (how the placement splits regions depends on
   * the limit). There is no field for a device value of the offset alignment, so it packs with the
   * WebGPU core default (256).
   *
   * The field is optional so as not to break callers without a device (estimates that hold only a
   * graph). Only the fields passed take part in the checks, and the missing side is not filled with
   * a default (so that the estimator alone never claims a boundary that no device actually has).
   * Intermediate packing alone needs a region limit even when unspecified, so it uses the larger of
   * the binding limit and the WebGPU core default. The range (a positive safe integer) is checked at
   * the entry regardless of the graph's shape.
   */
  readonly maxBufferSize?: number;
  /**
   * The granted value of `maxComputeWorkgroupsPerDimension` (`GPUDevice.limits` /
   * `readAdapterLimits`).
   *
   * Passed to the fusion pass as the device limit of that name, as execution passes it. Two built-in
   * rules read it: linearStaticQuantize's matcher and rowBlockAttention's build compute their tiled
   * workgroup counts under it and throw `DispatchLimitError` above it; an external rule's matcher
   * may read it too (`FusionMatchContext.limits`) and decline a window under it. When omitted, the
   * pass plans under a limit no dispatch count reaches (`Number.MAX_SAFE_INTEGER`), so a window
   * execution refuses for its dispatch count gets a number.
   * MUST: **required** together with `maxStorageBufferBindingSize` when {@link fusionRules} is
   * non-empty (the estimate fails loudly without them — a guessed limit would return numbers for a
   * plan the device does not make). The range (a positive safe integer) is checked at the entry
   * regardless of the graph's shape.
   */
  readonly maxComputeWorkgroupsPerDimension?: number;
  /**
   * The slot-backing keep budget (the same value as `SessionOptions.planBackingBudgetBytes`; default
   * `DEFAULT_PLAN_BACKING_BUDGET_BYTES` = 256 MiB).
   *
   * MUST: the check is the same as `createContainerSession` (anything but a non-negative safe
   * integer fails loudly). If only the estimate accepted a budget with which no Session can be
   * built, the result would be "estimated, but construction fails".
   * It affects only {@link AdmissionReport.peakAccountedBytes}; the per-scenario numbers do not move
   * (the budget is a quantity on the side of **how many** are kept, not the demand of one shape).
   * Budget 0 = always one, so the peak is the largest scenario, as before.
   */
  readonly planBackingBudgetBytes?: SessionOptions["planBackingBudgetBytes"];
  /**
   * The budget per row-block temporary (the same value as `SessionOptions.attentionRowBlockMaxBytes`;
   * omitted = no budget — ADR 0124).
   *
   * The row-block count is decided by the same derivation as execution (`rowBlockLimit` — the
   * smaller of the binding limit and this value). It affects the accounting split into row blocks
   * (the scores S and row statistics of states-form attention, the window temporaries of row-block
   * attention); the limit check of intermediate placement stays at the binding limit (as in
   * execution).
   * MUST: the check is the same as `createContainerSession` (anything but a positive safe integer
   * fails loudly).
   * MUST: a shape whose temporaries for a single row exceed this value fails loudly with the same
   * message as execution's plan derivation — the way for the estimate to learn of a budget violation
   * in advance (in execution it fails in a run after the weights are uploaded).
   */
  readonly attentionRowBlockMaxBytes?: SessionOptions["attentionRowBlockMaxBytes"];
  /**
   * The compute form of fused attention (the same value as `SessionOptions.attentionCompute`;
   * omitted = `"f32"`, the runtime default — the same precedent as `numerics`).
   *
   * It affects the in-node temporaries of fused attention ops (the width of one S element, whether
   * i8a8 quantisation temporaries exist — ADR 0124 decision 7), and with `"a8"` the estimate sees the
   * same decision as execution on the permutes a fused attention absorbs (perf-ledger F-3 A4 / F-8 —
   * the same `planFusions`). Combinations execution rejects (mask
   * × a8, GQA × a8, states form × anything but f32) fail loudly with the same test and message as
   * execution (the estimate never answers with numbers where execution would reject).
   * MUST: spelling and combinations (c16 × s16 with `attentionScoreStorage`) go through the same
   * check as `sessionOptionsViolation`.
   */
  readonly attentionCompute?: SessionOptions["attentionCompute"];
  /**
   * The storage form of fused attention's S (the same value as
   * `SessionOptions.attentionScoreStorage`; omitted = `"f32"`).
   * Eligibility (`attentionRoute`) is the same single function as in execution; ineligible shapes
   * are counted with f32 storage. `"none"` (the online kernel — ADR 0132) counts no S and no row
   * statistics for the nodes whose route takes it, only the a8 quantisation temporaries, and on those
   * nodes the estimate sees the same absorbed output permute as execution (perf-ledger F-3 A4 — the
   * same `planFusions`); it needs {@link attentionDevice}.
   */
  readonly attentionScoreStorage?: SessionOptions["attentionScoreStorage"];
  /**
   * The storage of full state slots (the same value as `SessionOptions.fullStateStorage`; omitted =
   * `"f32"`). `"f16"` halves the bytes of the full slots and leaves the sliding slots alone (the same
   * single function as the allocation), and on an f16 slot the resolved attention form
   * `"parallel-fused"` counts the temporaries of the unfused kernels, as execution runs them.
   * MUST: the spelling goes through the same check as `sessionOptionsViolation`.
   */
  readonly fullStateStorage?: SessionOptions["fullStateStorage"];
  /**
   * The device facts the online kernel's route reads (ADR 0132 decision 5): whether the device has
   * subgroups (`subgroups` and `subgroup-size-control` enabled and WGSL `subgroup_id` present) and
   * its granted `maxComputeWorkgroupStorageSize`.
   *
   * MUST: required when `attentionScoreStorage` is `"none"`, whatever the graph — without it the
   * estimate fails loudly at its entry instead of guessing a route (a device without subgroups and
   * with a 32 KiB limit runs the three dispatches with S, the others the online kernel without it).
   * Not read otherwise.
   * `onlineKeyWords` is the key-axis form the device's geometry profile chose for the online
   * kernel's Vᵀ (ADR 0132 addendum 2026-11-12 — it sizes the quantised Vᵀ); pass the facts of
   * `attentionDeviceFacts(gpu)`, which carry it where the profile has it.
   */
  readonly attentionDevice?: {
    readonly subgroups: boolean;
    readonly maxComputeWorkgroupStorageSize: number;
    readonly onlineKeyWords?: "tiled";
  };
  /**
   * The execution form of linear (the same value as `SessionOptions.linearCompute`; omitted =
   * `"f32"`, the runtime default).
   *
   * With `"a8"` the estimate sees the same linear-prologue decision as execution (perf-ledger F-4 —
   * the same `planFusions`, on the weights' storage from the residency plan): an elementwise producer
   * folded into an i8a8 linear's step ① has no output, so its bytes are not counted; and an i8a8
   * linear counts its two node temporaries (the quantized activations and their per-token scales —
   * the temporaries of the dispatch program execution builds, `linearProgramFor`) over its quantize
   * and GEMM dispatches. A borrowed weight's storage (`seat: "shared"`) is the lender's and unknown here, so
   * its linear is counted as a plain one, without the fold and without the temporaries
   * ({@link AdmissionReport.unaccounted}).
   * MUST: the spelling goes through the same check as `sessionOptionsViolation`.
   */
  readonly linearCompute?: SessionOptions["linearCompute"];
  /**
   * The expert cache (the same value as `SessionOptions.expertCache` — ADR 0146). With it the expert
   * weights count as their pools of their layer's `slots` experts (one count, or one per routed
   * layer — the same planner as construction), the slot
   * tables (one i32 per expert and routed layer) count with the uncompressed weights, and every
   * routed `topk` index counts as an output (the routing readback). A graph or a value the
   * construction refuses fails loudly with the same message.
   *
   * Not counted, and named in {@link AdmissionReport.unaccounted} instead: the staging ring (its
   * `MAP_WRITE | COPY_SRC` upload buffers are host-visible upload memory, the class of the
   * `writeBuffer` staging it replaces, which is not counted either) and the host tier of `hostBytes`
   * (RAM, not GPU memory).
   */
  readonly expertCache?: SessionOptions["expertCache"];
  /**
   * The packed int8 activations and the integer GEMV (the same values as the `SessionOptions`
   * fields of these names; omitted = off, as for the Session).
   *
   * The estimate plans fusion with them and with the levels of {@link numerics}, as execution does,
   * through the same mapping and the same checks as Session construction
   * (`sessionOptionsViolation`, so a combination no Session accepts fails loudly here too), and
   * counts the windows the fusions take in their post-fusion form
   * ({@link AdmissionScenario.workspaceBytes}).
   */
  readonly packedStaticQuantize?: SessionOptions["packedStaticQuantize"];
  /** See {@link packedStaticQuantize}. */
  readonly integerGemv?: SessionOptions["integerGemv"];
  /**
   * The fusion rules written outside the runtime (the same value as `SessionOptions.fusionRules` —
   * ADR 0148). The estimate plans with them first and in their order, as a Session given them does,
   * with the same checks of the list (a value that is not a defined rule, or a rule given twice,
   * fails loudly).
   *
   * MUST: when the list is non-empty, {@link maxStorageBufferBindingSize} and
   * {@link maxComputeWorkgroupsPerDimension} are both required (a rule's matcher may read them).
   * A window a rule takes is counted in its post-fusion form: the step's output and the temporaries
   * it declares, with the reads and writes of its kernels' WGSL storage declarations. A step
   * execution refuses (a dispatch that writes a binding other than the output or a temporary, an
   * output no dispatch writes, a malformed operand, a temporary bound outside its live range, two
   * different WGSL texts under one pipeline key) makes the estimate fail with the same refusal. The
   * estimate does not run the checks recipe derivation makes on a dispatch itself (its workgroup
   * counts, its params): such a step gets a number and fails at the first run's plan derivation.
   */
  readonly fusionRules?: SessionOptions["fusionRules"];
  /**
   * Test only (`DISABLED_FUSION_RULES` — the same value as on `SessionOptions`): the estimate plans
   * with those rules left out, as the Session given it does, and a name outside the rule list fails
   * loudly with the same check.
   */
  readonly [DISABLED_FUSION_RULES]?: SessionOptions[typeof DISABLED_FUSION_RULES];
};

/** The options the fusion pass reads that an estimate takes (every one but `ROW_BLOCK_SPLIT`). */
type EstimateFusionKey = Exclude<keyof SessionFusionOptions, typeof ROW_BLOCK_SPLIT>;

/** Whether two types are the same type (not merely assignable either way). */
type SameType<A, B> =
  (<T>() => T extends A ? 1 : 2) extends <T>() => T extends B ? 1 : 2 ? true : false;

/** The keys of {@link EstimateFusionKey} that {@link EstimateOptions} lacks or types differently. */
type UnmirroredFusionKey = {
  [Key in EstimateFusionKey]-?: Key extends keyof EstimateOptions
    ? SameType<EstimateOptions[Key], SessionFusionOptions[Key]> extends true
      ? never
      : Key
    : Key;
}[EstimateFusionKey];

/**
 * Compile-time check that {@link EstimateOptions} declares every option the fusion pass reads with
 * the Session's type: a key that drifts turns this into a type that names it, which no estimate
 * options satisfy (`estimateFusionFacts` checks its argument against it).
 */
type MirrorsSessionFusionOptions = [UnmirroredFusionKey] extends [never]
  ? EstimateOptions
  : { readonly fusionOptionNotMirrored: UnmirroredFusionKey };

/**
 * What is not accounted for (a constant).
 *
 * MUST: list every item known to be "not included". Leaving it empty would let the estimate be
 * read as if it were an upper bound (exactly why ADR 0070 decision 5 required the unaccounted
 * field).
 */
const UNACCOUNTED: readonly string[] = Object.freeze([
  "Fusion the options passed do not describe: the estimate plans fusion as a Session built with the same options does (the fusion knobs, the fusionRules given, the weights' storage from the residency plan) and counts every fused step it plans, built-in or external, after fusion with the temporaries its rule declares, and the producers and permutes a node step absorbs as absent; a knob omitted is planned at the runtime default, so a window a Session folds under a knob the estimate was not given is counted in its unfused form",
  "Quantized intermediates of linear i8a8 whose weight is borrowed (SessionOptions.sharedWeights — its storage is the lender's and unknown to the estimate, so the linear is counted as a plain one; with any other weight they are counted when linearCompute 'a8' is passed; every other fusion decision of the estimate reads a borrowed weight as f32 too, so a linear → static_quantize fold or a packed int8 pairing execution makes on the lender's storage is counted unfused), and the in-node temporaries of conv3d i8a8 (convCompute 'a8' — the estimate takes no convCompute). The in-node temporaries of attention are counted — the score S of states-form attention and the row statistics stateAttentionReduce needs, and the score S, row statistics and i8a8 quantized intermediates of the fused attention op with the head-major copies it makes for absorbed permutes (counted with the runtime default f32 unless attentionCompute / attentionScoreStorage is passed; without maxStorageBufferBindingSize only the shapes whose block count is the same on every device are counted [shapes that fit in one block under the WebGPU core default, and shapes whose attentionRowBlockMaxBytes is at most the core default], and no number is returned for the others) — and so are those of group_norm and of the two-phase argmax / topk",
  "params buffers (kernel constants — resident for the Session's lifetime, content-addressed cache)",
  "The implementation staging of queue.writeBuffer (not released until the submit completes)",
  "The retirement window (slot backings retired by a budget overrun / the plan LRU eviction are not destroyed before the next plan's allocation and live until the cleanup after flush, so that run holds the retired backings and the new ones at the same time)",
]);

/**
 * {@link UNACCOUNTED} under the expert cache (ADR 0146): its staging ring, and its host tier when
 * `hostBytes` is set. Without the option the list is {@link UNACCOUNTED} itself (not a byte of the
 * report changes).
 */
const EXPERT_UNACCOUNTED: readonly string[] = Object.freeze([
  ...UNACCOUNTED,
  "The expert cache's staging ring (MAP_WRITE | COPY_SRC upload buffers of up to 32 experts — host-visible upload memory like the writeBuffer staging it replaces)",
]);
const EXPERT_HOST_UNACCOUNTED: readonly string[] = Object.freeze([
  ...EXPERT_UNACCOUNTED,
  "The expert cache's host tier (expertCache.hostBytes of experts in RAM — host memory, not GPU memory)",
]);

/**
 * Looks up a resolved shape (planGraph lists every value, so a missing one is a bookkeeping break).
 */
const shapeOf = (
  shapes: ReadonlyMap<string, readonly number[]>,
  name: string,
): readonly number[] => {
  const shape = shapes.get(name);
  if (shape === undefined) throw new ExecutionError(`Shape of value '${name}' is unresolved`);
  return shape;
};

/**
 * The axis that carries the physical chunk rows `M`.
 *
 * MUST: the source of truth for the position is **the op contract** (ops/shapes.ts). States-form
 * attention has `q[B,H,M,D]` / `k`,`v``[B,Hkv,M,D]` (the contract also checks that M agrees across
 * q / k / v), `state_append` has `x[B,Hkv,M,D]`; both use axis 2. Writing another axis here would
 * make the estimator alone treat a different dimension than execution as the chunk rows and confuse
 * prefill / decode.
 */
const CHUNK_ROW_AXIS = 2;

/**
 * The **dimension declarations** that decide the physical chunk rows `M` (symbolic ones only,
 * deduplicated).
 *
 * The test is "inputs of nodes with a non-empty states field" = the states-form test itself (ADR
 * 0067 decision 4 — the same node set that `buildStateAttention` / `buildStateAppend` in
 * recipe-builders/attention.ts push to `states.chunkRows`). Numeric dimensions are shapes that do not
 * move with a symbol, so they are not collected — the decode step of such a shape runs with the same
 * physical chunk rows as prefill and `queryLength = 1`, so the two scenarios correctly give the same
 * number. Whether a numeric `M` is in the set the context allows is a separate check:
 * {@link stateChunkRows} is matched per scenario (it need not equal `chunkLength`).
 */
const chunkRowDims = (graph: IrGraph): readonly string[] => {
  const declared = new Map<string, readonly IrDim[]>();
  for (const spec of graph.inputs) declared.set(spec.name, spec.shape);
  for (const [name, value] of Object.entries(graph.values)) declared.set(name, value.shape);
  const dims = new Set<string>();
  for (const node of graph.nodes) {
    if (Object.keys(node.states).length === 0) continue;
    // planGraph fails names without a declaration (values that are only initializers and the like)
    // — skip them here.
    for (const name of node.ins) {
      const dim = declared.get(name)?.[CHUNK_ROW_AXIS];
      if (typeof dim === "string") dims.add(dim);
    }
  }
  return [...dims];
};

/**
 * The physical chunk row counts used by the state nodes of a resolved plan (equal values folded).
 *
 * MUST: the nodes and axis collected are the same as execution's collection (`buildStateAttention`
 * in recipe-builders/attention.ts pushes `q[2]`, `buildStateAppend` pushes `x[2]`, to
 * `states.chunkRows`) — both the {@link CHUNK_ROW_AXIS} of the first input. For readonly states-form
 * attention the shape layer guarantees M = 1 for `q`, so collecting it does not change the test
 * against the allowed set (which always contains 1).
 */
const stateChunkRows = (nodes: readonly NodePlan[]): ReadonlySet<number> => {
  const rows = new Set<number>();
  for (const step of nodes) {
    if (Object.keys(step.node.states).length === 0) continue;
    rows.add(step.inputShapes[0][CHUNK_ROW_AXIS]);
  }
  return rows;
};

/**
 * Checks and copies the bindings used to resolve value shapes.
 *
 * MUST: do not accept states-only symbols here (the same division as `bindSymbols` — the source of
 * truth for capacity is on the `createGenerationContext` side, and accepting them here would be a
 * silent wrong answer, "passed a state capacity but got 0"). An unbound symbol fails loudly (no
 * silent 0).
 * MUST: do not accept the chunk-row symbols here either (their binding points are
 * `options.generation.chunkLength` and the decode shape's 1 — a third binding point whose value
 * changes per scenario). Accepting and overriding them would be a silent override, "passed a value
 * fixed for prefill but got decode's number"; accepting and preferring them would collapse the two
 * scenarios into the same shape.
 */
const planBindings = (
  graph: IrGraph,
  bindings: SymbolBindings | undefined,
  chunkSymbols: ReadonlySet<string>,
): SymbolBindings => {
  // resolveBindings owns the checks that the symbol exists and is a non-negative integer, and the
  // null-prototype container.
  const resolved = resolveBindings(graph, bindings);
  const statesOnly = statesOnlySymbols(graph);
  for (const sym of Object.keys(resolved)) {
    if (statesOnly.has(sym)) {
      throw new ExecutionError(
        `Binding '${sym}' is a states-only symbol — give it in options.generation.bindings`,
      );
    }
    if (chunkSymbols.has(sym)) {
      throw new ExecutionError(
        `Binding '${sym}' is the physical chunk-row symbol M — its values are derived from options.generation.chunkLength` +
          " (prefill shape) and 1 (decode shape) (the two execution shapes)",
      );
    }
  }
  for (const sym of graph.symbols) {
    if (statesOnly.has(sym) || chunkSymbols.has(sym) || Object.hasOwn(resolved, sym)) continue;
    throw new ExecutionError(
      `Symbol '${sym}' is not bound (its value must be given in options.bindings)`,
    );
  }
  return resolved;
};

/**
 * The bindings of a scenario with `rows` chunk rows (adds the chunk symbols to a copy of `base`).
 *
 * MUST: the inverse solve is the same single function as execution ({@link solveDim} — the one
 * `bindSymbols` uses to solve bindings from the actual input sizes). Accepting a derived form
 * (`2M`) with rounding would return numbers estimated for a chunk one row off the declaration,
 * looking as if "it runs in that shape".
 */
const bindChunkRows = (
  base: SymbolBindings,
  dims: readonly string[],
  rows: number,
  scenario: string,
): SymbolBindings => {
  const bindings: Record<string, number> = Object.assign(Object.create(null), base);
  for (const dim of dims) {
    const expr = parseDim(dim);
    const solved = solveDim(expr, rows);
    if (solved === undefined) {
      throw new ExecutionError(
        `Scenario '${scenario}': physical chunk row count ${rows} does not have the declared form '${dim}'` +
          ` (needs a row count divisible by ${expr.coeff} and at least ${expr.offset})`,
      );
    }
    if (Object.hasOwn(bindings, expr.sym) && bindings[expr.sym] !== solved) {
      throw new ExecutionError(
        `Scenario '${scenario}': conflicting bindings for symbol '${expr.sym}' (${bindings[expr.sym]} and ` +
          `${solved}) — the chunk-row declarations disagree within one graph`,
      );
    }
    bindings[expr.sym] = solved;
  }
  return bindings;
};

/**
 * Range check of a device-limit field (optional; if given, a positive safe integer).
 *
 * MUST: place it at the entry, not inside the readers (`stateAttentionTemps` /
 * `assertSlotWithinLimits`) — if an invalid value passed silently only for graphs that do not read
 * it, the location of the range check would be invisible to the caller.
 */
const assertLimitOption = (name: string, limit: number | undefined): void => {
  if (limit !== undefined && (!Number.isSafeInteger(limit) || limit < 1)) {
    throw new ExecutionError(`options.${name} ${limit} must be a positive safe integer`);
  }
};

/**
 * The estimate of the state slots (the same formula as {@link GenerationContext}'s allocation — no
 * copied values).
 */
const stateEstimate = (
  graph: IrGraph,
  spec: GenerationContextSpec | undefined,
  limits: SlotLimits,
  fullStateStorage: StateStorage,
): {
  readonly bytes: number;
  readonly shapes: ReadonlyMap<string, readonly number[]> | undefined;
  readonly bindings: SymbolBindings | undefined;
} => {
  if (spec === undefined) return { bytes: 0, shapes: undefined, bindings: undefined };
  const names = Object.keys(graph.states);
  // MUST: do not accept generation for a graph without states declarations (a form
  // `GenerationContext.create` rejects. Letting it through would return an estimate counting "the
  // bytes of a context that cannot be built").
  if (names.length === 0) {
    throw new ExecutionError(
      "This graph has no states declarations (no GenerationContext can be created, so do not pass options.generation)",
    );
  }
  // MUST: return no estimate for a spec the real construction (GenerationContext.create) rejects —
  // ranges go through the same checks (assertChunkLength / assertChunkBuckets), per-slot sizes
  // through the same `assertSlotWithinLimits` (in the loop below).
  assertChunkLength(spec.chunkLength);
  assertChunkBuckets(spec.chunkBuckets, spec.chunkLength);
  const bindings = resolveBindings(graph, spec.bindings);
  const shapes = new Map<string, readonly number[]>();
  const windows = slidingSlotWindows(graph);
  let bytes = 0;
  for (const name of names) {
    const shape = resolveSlotShape(name, graph.states[name].shape, bindings);
    shapes.set(name, shape);
    // A borrowing context does not allocate borrowed slots (external — ADR 0096, addendum of
    // 2026-09-08 on stage 2). The shape is resolved because the temporaries (S / row statistics)
    // need it, but no byte is counted (the same branch as `GenerationContext.create`'s allocation =
    // estimate and real construction claim the same number).
    if (graph.states[name].external) continue;
    const byteLength = stateSlotBytes(name, shape, windows.has(name), fullStateStorage);
    // MUST: check the per-slot limits at the same point and with the same check as the real
    // construction (`GenerationContext.create`) (ADR 0066 addendum 5). Without it, a path where a
    // CLI lets the estimate double as the value check of `--capacity` (examples/shared/gemma-main.ts,
    // removed in 0.15) would "show numbers at startup and fail on the first turn".
    assertSlotWithinLimits(name, shape, byteLength, limits);
    bytes += byteLength;
  }
  // One logical-length uniform per context (independent of the slot count).
  return { bytes: bytes + LENGTHS_BYTES, shapes, bindings };
};

/**
 * The estimate of the weights. Both the classification and the declared bytes come from the result
 * of **the same planner as Session construction** ({@link planWeightResidency}), and the expansion
 * from residency class (`seat`) to real buffers goes through the same single function as
 * construction / the limit check ({@link planWeightBuffers}) — rewriting the classification or
 * expansion here would let the estimator keep claiming a different number, with no exception or
 * warning, against an implementation fixed on one side only (the MUST of the module doc).
 *
 * This only adds the categorisation per residency class. Alignment padding and the buffer floor
 * ({@link toSizeClass}) belong to `WeightBuffer.byteLength` — equal to the 4-byte round-up of
 * `alignF16Payload` / `alignI8Payload` combined with the `Math.max(4, …)` of `allocHostWritten`.
 */
const weightEstimate = (
  residency: ReadonlyMap<string, WeightResidency>,
): { readonly compressed: number; readonly uncompressed: number; readonly expanded: number } => {
  let compressed = 0;
  let uncompressed = 0;
  let expanded = 0;
  for (const buffer of planWeightBuffers(residency)) {
    switch (buffer.seat) {
      case "raw":
        // Uncompressed storage: the raw bytes are the GPU representation as is (the third branch in
        // the executor).
        uncompressed += buffer.byteLength;
        break;
      case "expanded":
        // Ineligible weights are expanded to f32 on the CPU at load (zero VRAM saving).
        // MUST: only this field counts bytes before alignment — the diagnostic
        // `storage.hostExpandedBytes` sums the real bytes passed to writeBuffer and has no 4-byte
        // floor, so switching this to the allocation size would silently break "exact
        // correspondence" for models with zero-element tensors.
        expanded += buffer.declaredBytes;
        break;
      // Compressed residency counts **both** the payload and the companion scale (the same rule as
      // the executor's residentCompressedBytes — the field represents the bytes the GPU actually
      // holds, so leaving the scale out would disagree with the measurement). Both are listed as
      // `WeightBuffer`s.
      case "f16":
      case "bf16":
      case "i8":
      case "i4":
      case "i4f16":
      case "i2":
        compressed += buffer.byteLength;
        break;
      default: {
        // MUST: stop an unhandled residency class here. If the switch fell through, that buffer's
        // bytes would enter none of the three fields and `resident.weights.totalBytes` would keep
        // claiming less than the real load (the estimate does not stop execution, so a drift would
        // not turn anything red). It is unreachable by type; this branch exists to turn a missed
        // wiring red at compile time when a residency class is added.
        const unhandled: never = buffer.seat;
        throw new ExecutionError(`Unhandled residency class: ${JSON.stringify(unhandled)}`);
      }
    }
  }
  return { compressed, uncompressed, expanded };
};

/**
 * Whether it is states-form attention (ADR 0067 decision 4 — **the presence of the field decides
 * the form**).
 *
 * MUST: the test is the same single condition as `#buildStep` in recipe-builder (op is `attention`
 * and the `states` field is non-empty). A different condition would make the estimator alone mix up
 * the temporaries of a separate kernel family that shares not a single byte with fused attention.
 */
const isStateAttention = (node: NodePlan): boolean =>
  node.contract.kind === "attention" && Object.keys(node.node.states).length > 0;

/**
 * The partial-result temporary of the two-phase argmax / topk(k=1) (long rows — the "two-phase
 * split" section of src/kernels/argmax.ts).
 * The path is chosen through the same pure functions as the execution phase, `argmaxSplitGroups` /
 * `topkOneSplitGroups` — rewriting the threshold here would let the estimator keep claiming a
 * different number against an implementation fixed on one side only.
 * The one-dispatch form (short rows) returns 0.
 */
const selectionSplitTempBytes = (node: NodePlan): number => {
  if (
    node.node.op !== "argmax" &&
    !(node.node.op === "topk" && topkK(node.node.attrs, "topk estimate") === 1)
  )
    return 0;
  const input = node.inputShapes[0];
  const dim = input[input.length - 1];
  const groups = node.node.op === "topk" ? topkOneSplitGroups(dim) : argmaxSplitGroups(dim);
  return groups === 0 ? 0 : argmaxSplitPartialBytes(numel(input.slice(0, -1)), groups);
};

/**
 * Lists, in row-block order, the in-node temporaries (scores S and row statistics) of one
 * states-form attention node.
 *
 * They always appear regardless of whether fusion applies, and their size is proportional to the
 * column capacity (full = the slot capacity `C` / sliding = the window's resident width `W−1+M`),
 * so in graphs with variable capacity they dominate the intermediates.
 *
 * MUST: take the formulas only from {@link planStateAttention} (the single function shared with the
 * execution plan's `buildStateAttention`). Rewriting them here would let the estimator keep claiming
 * a different number, with no exception or warning, against an implementation fixed on one side
 * only (the MUST of the module doc). This only translates the estimate-specific material (the
 * symbol-resolved slot shapes) into geometry.
 * MUST: without `maxStorageBufferBindingSize`, fail loudly. The count is decided only by the
 * device's granted limit (and the user's budget), so filling a default would claim "a temporary
 * size that no device produces".
 * MUST: combine the budget (`budget` — `EstimateOptions.attentionRowBlockMaxBytes`) with the binding
 * limit through the same `rowBlockLimit` as execution (ADR 0124 decision 7).
 * NOTE: the range (a positive safe integer) is checked at the entry of {@link estimateGraphMemory} —
 * graphs without states-form attention do not pass through here, so placing it inside would put
 * the check where the caller cannot see it.
 */
const stateAttentionTemps = (
  node: NodePlan,
  stateShapes: ReadonlyMap<string, readonly number[]> | undefined,
  limit: number | undefined,
  budget: number | undefined,
  stateAttentionReduce: StateAttentionReduce,
  fullStateStorage: StateStorage,
): readonly StateAttentionBlock[] => {
  const q = node.inputShapes[0];
  const where = `attention (states) [${q.join(",")}]`;
  if (limit === undefined) {
    throw new ExecutionError(
      `${where}: the temporaries of states-form attention need options.maxStorageBufferBindingSize` +
        " (the row-block count is decided by the device's granted limit alone)",
    );
  }
  const [batch, heads, chunkRows] = q;
  // The k / v slots have the same shape (checked by the shape layer), so the capacity is taken from
  // one of them.
  const slotName = node.node.states["k"];
  const slotShape = slotName === undefined ? undefined : stateShapes?.get(slotName);
  if (slotShape === undefined) {
    throw new ExecutionError(
      `${where}: the resolved capacity of state slot 'k' cannot be looked up` +
        " (an estimate without a GenerationContext cannot count states-form attention)",
    );
  }
  const window = stateWindow(node.node.attrs, where) ?? 0;
  // `forced`, which sets the row-block count explicitly (the test-only `ROW_BLOCK_SPLIT`), is not
  // passed — `EstimateOptions` has no field for it and production callers do not use it (the
  // estimate claims only the default equal split).
  return planStateAttention(
    {
      batchHeads: batch * heads,
      chunkRows,
      capacity: slotShape[2],
      window,
      fuseStatsPv:
        node.node.ins.length === 3 &&
        stateFusesStatsPv(
          stateAttentionReduce,
          slotStateStorage(fullStateStorage, stateSliding(window)),
        ),
    },
    rowBlockLimit(limit, budget),
  ).blocks;
};

/**
 * The storage roles of one pipeline key in an estimate call, with the WGSL they were parsed from
 * when the key is an external rule's (`undefined` for a built-in key — {@link fusedStepProgram}).
 */
type KernelRoles = {
  readonly roles: StorageRoles;
  readonly wgsl: string | undefined;
};

/**
 * The allocation program of one fused step of any rule, built-in or external — the bookkeeping of
 * `#buildStep` / `#buildFused` in recipe-builder, taken from the same device-free derivation
 * (fused-step-layout.ts): the output spec from {@link stepOutputs}, the temporaries in allocation
 * order and what every binding points at from {@link fusedStepLayout}, the release list from
 * {@link stepReleases}. What a binding reads or writes comes from **the dispatch's WGSL storage
 * declarations**, as in execution ({@link parseStorageRoles}, memoised per pipeline key in `roles`
 * for one estimate call — the pipeline cache's key is execution's identity of a kernel too).
 * A built-in key is memoised by the key alone: its key → WGSL identity is pinned by the codegen
 * snapshots, and generating its WGSL again per step would cost time on large graphs. An external
 * rule's key keeps its WGSL with the entry, and a second, different text under it fails as the
 * pipeline cache fails it ({@link pipelineKeyConflict}, rethrown naming the rule as below) — in one
 * step, across steps or across the scenarios of the call.
 *
 * A bind that is a weight (an initializer — resident for the Session's lifetime) and a
 * `weightScale` operand have no slot, as in execution's transient program (a resident source).
 * An external rule's dispatches are checked as execution checks them (`assertExternalWrites` per
 * dispatch, `assertExternalOutputWritten` after the last), and a failure while they are resolved is
 * rethrown naming the rule (`ruleFailure`), so the estimate returns no number for a step execution
 * refuses. A dispatch of any rule that binds a temporary outside its live range fails with the
 * recipe declaration check's test and message ({@link assertTempBoundInLiveRange}, which
 * `validateStepRecipe` runs), and a binding with no WGSL storage declaration with execution's message
 * (`buildTransientProgram` in recipe.ts) — both outside the rule's wrapping, as there.
 */
const fusedStepProgram = (
  step: FusedStep,
  graph: IrGraph,
  bookkeeping: OutputBookkeeping,
  roles: Map<string, KernelRoles>,
): TransientStepSpec => {
  const external = isExternalRuleName(step.rule);
  const rolesOf = (dispatch: FusedStep["dispatches"][number]): StorageRoles => {
    const known = roles.get(dispatch.key);
    if (!external) {
      if (known !== undefined) return known.roles;
      const parsed = parseStorageRoles(dispatch.wgsl());
      roles.set(dispatch.key, { roles: parsed, wgsl: undefined });
      return parsed;
    }
    // As the pipeline cache's `get`: the text is generated for every dispatch, and a key already
    // held with another text is refused before anything else of the dispatch is read.
    const wgsl = dispatch.wgsl();
    if (known !== undefined) {
      if (known.wgsl !== wgsl) throw pipelineKeyConflict(dispatch.key);
      return known.roles;
    }
    const parsed = parseStorageRoles(wgsl);
    roles.set(dispatch.key, { roles: parsed, wgsl });
    return parsed;
  };
  const output: TransientRef = { kind: "value", name: step.outputName };
  let resolved: {
    readonly layout: FusedStepLayout;
    readonly dispatches: readonly {
      readonly roles: StorageRoles;
      readonly refs: readonly (TransientRef | undefined)[];
    }[];
  };
  try {
    const layout = fusedStepLayout(step);
    const dispatchRoles: StorageRoles[] = [];
    const dispatches = step.dispatches.map((dispatch, index) => {
      const dispatchRole = rolesOf(dispatch);
      const { operands } = layout.dispatches[index];
      if (external) {
        assertExternalWrites(step, index, operands, dispatchRole);
        dispatchRoles.push(dispatchRole);
      }
      const refs = operands.map((operand): TransientRef | undefined => {
        switch (operand.kind) {
          case "output":
            return output;
          case "temp":
            return { kind: "temp", id: operand.temp };
          case "weightScale":
            return undefined;
          case "bind":
            return Object.hasOwn(graph.initializers, operand.name)
              ? undefined
              : { kind: "value", name: operand.name };
          case "unresolved":
            // A bind index outside the binds, or a temporary bound before its allocation — the
            // failure execution throws where it resolves the binding.
            throw new ExecutionError(`fusion rule '${step.rule}': ${operand.reason}`);
          default: {
            const unhandled: never = operand;
            throw new ExecutionError(`Unhandled fused operand: ${JSON.stringify(unhandled)}`);
          }
        }
      });
      return { roles: dispatchRole, refs };
    });
    if (external) assertExternalOutputWritten(step, layout, dispatchRoles);
    resolved = { layout, dispatches };
  } catch (error) {
    if (!external) throw error;
    throw ruleFailure(step.rule, "resolving its step's dispatches", error);
  }
  const outputs = transientOutputs(step, bookkeeping);
  // A temporary bound after its release still resolves in the layout; execution refuses it in the
  // recipe's declaration check, after the step's dispatches are resolved and outside the rule's
  // wrapping (`validateStepRecipe`) — the same test and message.
  for (const [index, { operands }] of resolved.layout.dispatches.entries()) {
    for (const [slot, operand] of operands.entries()) {
      if (operand.kind !== "temp") continue;
      assertTempBoundInLiveRange(
        outputs.map((spec) => spec.name),
        index,
        step.dispatches[index].key,
        slot + 1,
        operand.temp,
        resolved.layout.temps[operand.temp],
      );
    }
  }
  const dispatches = resolved.dispatches.map(({ roles: dispatchRole, refs }, index) => {
    const reads: TransientRef[] = [];
    const writes: TransientRef[] = [];
    refs.forEach((ref, slot) => {
      if (ref === undefined) return;
      // Binding 0 is params, so the operands start at binding 1.
      const binding = slot + 1;
      if (dispatchRole.writes.has(binding)) writes.push(ref);
      else if (dispatchRole.reads.has(binding)) reads.push(ref);
      else {
        throw new ExecutionError(
          `dispatch '${step.dispatches[index].key}' binding ${binding} has no WGSL storage declaration` +
            " (the read / read-write role cannot be taken from it)",
        );
      }
    });
    return { reads, writes };
  });
  return {
    outputs,
    temps: resolved.layout.temps,
    dispatches,
    releases: stepReleases(step),
  };
};

/**
 * The output specs of one step as the transient plan takes them ({@link stepOutputs} — the same
 * call execution makes; an alias points at the value name of the step's first input, which the
 * plan resolves to no slot when it is a graph input or a weight, as execution's resident source).
 */
const transientOutputs = (step: ExecStep, bookkeeping: OutputBookkeeping): TransientOutputSpec[] =>
  stepOutputs<string | undefined>(
    step,
    bookkeeping,
    step.kind === "node" ? step.plan.node.ins[0] : undefined,
  ).map((output) => ({
    name: output.name,
    kind: output.kind,
    byteLength: output.kind === "alloc" ? output.byteLength : 0,
    source: output.kind === "alias" ? output.source : undefined,
    uses: output.uses,
    pinned: output.pinned,
  }));

/**
 * The execution options the intermediate accounting reads (the same values as the Session — after
 * the range checks at the entry of {@link estimateGraphMemory}).
 */
type TransientKnobs = {
  readonly stateAttentionReduce: StateAttentionReduce;
  readonly fullStateStorage: StateStorage;
  /** The budget per row-block temporary (`undefined` = no budget — ADR 0124). */
  readonly attentionRowBlockMaxBytes: number | undefined;
  /**
   * The device facts of the online kernel's route: `EstimateOptions.attentionDevice`, or
   * {@link UNREAD_ATTENTION_DEVICE} on a seat whose route never reads them (the entry of
   * {@link estimateGraphMemory} rejects `"none"` without the facts).
   */
  readonly attentionDevice: AttentionDeviceFacts;
  /**
   * What the fusion pass plans under ({@link transientSlotBytes}). Its knobs are also the seats the
   * in-node accounting reads (the attention's compute form and S storage, the linear's compute form —
   * the values Session construction fills in, read from this one place).
   */
  readonly fusion: EstimateFusionFacts;
  /**
   * Whether a linear may take the split-K GEMM (`EstimateOptions[LINEAR_SPLIT_K]`), with the device
   * facts its rule reads: the default profile the estimate builds programs for (it carries no
   * grid-fill rule, so the rule splits nothing) and the binding limit of the options.
   */
  readonly linearSplitK: LinearKnobs["linearSplitK"];
};

/** The attention seats of the fusion facts' knobs (the defaults Session construction fills in). */
const attentionSeats = (knobs: TransientKnobs): AttentionSeats => ({
  attentionCompute: knobs.fusion.knobs.attentionCompute,
  attentionScoreStorage: knobs.fusion.knobs.attentionScoreStorage,
});

/**
 * The facts the estimate plans fusion under: the Session's ({@link SessionFusionFacts}) without the
 * graph's use counts and output names and without the binding limit, which the intermediate
 * accounting derives itself (the same value its placement uses), plus the dispatch-count limit.
 */
export type EstimateFusionFacts = Omit<
  SessionFusionFacts<FusionRuleName | ExternalRuleName>,
  "useCounts" | "outputNames" | "limits"
> & {
  /** `EstimateOptions.maxComputeWorkgroupsPerDimension`, or `Number.MAX_SAFE_INTEGER` without it. */
  readonly maxComputeWorkgroupsPerDimension: number;
};

/**
 * The fusion facts of an estimate, derived as Session construction derives its own: the rule list
 * (`sessionFusionRules`), the knobs (`sessionFusionKnobs` — the disabled rule names checked against
 * that list), the weights' storage from the residency plan (`plannedResidentWeights`) and the
 * weights an external step may not bind (`sharedOrPooledWeights`, with the expert plan's pooled
 * weights — `pooled` — as the executor takes its pool's). The GEMV choices are the default
 * profile's: an estimate has no adapter. An embedded table without `linearGemv` resolves to them.
 * NOTE: a table that carries its own makes this plan an approximation of the Session's in two
 * places. Of the choices, the fusion pass reads which shapes have a parallel row (the
 * linear → static_quantize fusion) and a row's packed-activation flag (the packed pairing); under
 * the private split-K key the linear selection reads which shapes have a parallel row too, because
 * the split-K entry comes after the GEMV family's, and the split's partial sums are a temporary; no
 * size reads the rest (the sequential variants, a row's lanes, staged flag and row block: the
 * kernels they select hold no temporary). Every embedded table adds parallel rows — `nvidia-ampere`
 * on one shape (bf16), `nvidia-blackwell` on 20 (5 of them bf16), `apple-metal-3` on 13 (3 of them
 * bf16) —, removes none and keeps every packed flag (tests/linear_gemv_profile_test.ts pins every
 * table): on such an adapter a linear of one of those shapes that feeds a `static_quantize`, at
 * `reorder` and up to 8 rows, folds in the Session and not here. No graph of a Gemma 4 distribution
 * has one, so their plans are the Session's (docs/limitations.md, the `workspaceBytes` section).
 * Under the split-K key, a linear of one of those shapes that the default's choices leave to the
 * split-K GEMM takes the parallel GEMV in the Session: the estimate counts partial sums that Session
 * does not allocate, an overcount (tests/estimate_fused_steps_test.ts states it on bf16
 * `[1536, 2048]` at 4 rows under `nvidia-ampere`'s choices: 196,608 bytes).
 *
 * `options` are checked values (the entry of {@link estimateGraphMemory} ran
 * `sessionOptionsViolation` on them); `attentionDevice` is the checked device facts or the
 * stand-in of a seat that never reads them.
 * MUST: a non-empty `fusionRules` without both device limits fails loudly (`ExecutionError`): an
 * external rule's matcher may read the limits and decline a window, so a guessed limit would return
 * numbers for a plan the device does not make.
 * MUST: the test-only row-block split (`ROW_BLOCK_SPLIT`) is not taken, even when `options` is a
 * Session's options object that carries it (the reason of {@link stateAttentionTemps}).
 */
export const estimateFusionFacts = (
  residency: ReadonlyMap<string, WeightResidency>,
  pooled: Parameters<typeof sharedOrPooledWeights>[1],
  options: EstimateOptions,
  attentionDevice: AttentionDeviceFacts,
): EstimateFusionFacts => {
  const rules = sessionFusionRules(options.fusionRules);
  if (
    options.fusionRules !== undefined &&
    options.fusionRules.length > 0 &&
    (options.maxStorageBufferBindingSize === undefined ||
      options.maxComputeWorkgroupsPerDimension === undefined)
  ) {
    throw new ExecutionError(
      "options.fusionRules needs options.maxStorageBufferBindingSize and options.maxComputeWorkgroupsPerDimension" +
        " (an external rule's matcher may read the device limits and decline a window)",
    );
  }
  return {
    rules,
    knobs: {
      ...sessionFusionKnobs(options satisfies MirrorsSessionFusionOptions, rules),
      rowBlockSplit: undefined,
    },
    attentionDevice,
    linearGemv: DEFAULT_GEOMETRY_PROFILE.linearGemv,
    residentWeights: plannedResidentWeights(residency),
    sharedOrPooledWeights: sharedOrPooledWeights(residency, pooled),
    maxComputeWorkgroupsPerDimension:
      options.maxComputeWorkgroupsPerDimension ?? Number.MAX_SAFE_INTEGER,
  };
};

/**
 * The row blocks of one fused attention op node (the same `planAttentionBlocks` × `rowBlockLimit` as
 * execution).
 *
 * MUST: when no binding limit (`limit` — `EstimateOptions.maxStorageBufferBindingSize`) is passed
 * and the count could change with the actual binding limit, fail loudly (the same reason as the
 * states-form {@link stateAttentionTemps} — dividing by the core default could let the estimate
 * alone claim a count that no device produces; ADR 0124 decision 7). A device's granted binding
 * limit is at least the WebGPU core default (128 MiB), so even without a limit the following two
 * have the same count on every device and may be counted with the core default: ① shapes that fit
 * in one block under the core default (one block on every device) ② shapes whose budget is at most
 * the core default (the limit is then the budget itself on every device).
 */
const fusedAttentionBlocks = (
  extent: Parameters<typeof planAttentionBlocks>[0],
  limit: number | undefined,
  budget: number | undefined,
  where: string,
): ReturnType<typeof planAttentionBlocks> => {
  if (limit !== undefined) return planAttentionBlocks(extent, rowBlockLimit(limit, budget));
  const core = CORE_TRANSIENT_LIMITS.maxStorageBufferBindingSize;
  if (budget === undefined || budget > core) {
    // S and row statistics with every row in one block, undivided by a limit (only checks whether
    // one block fits — the count comes from the single call below).
    const whole = planAttentionBlocks(extent, Number.MAX_SAFE_INTEGER);
    if (whole.length !== 1 || Math.max(whole[0].scoreBytes, whole[0].statsBytes) > core) {
      throw new ExecutionError(
        `${where}: the temporaries of fused attention do not fit in one block under the WebGPU core default binding limit (${core}B), so` +
          " options.maxStorageBufferBindingSize is needed (the row-block count changes with the device's granted" +
          " limit)",
      );
    }
  }
  return planAttentionBlocks(extent, rowBlockLimit(core, budget));
};

/**
 * The row-block count of one decomposed row-block attention window, checked when no binding limit
 * is passed (ADR 0124 decision 7 — the same rule as {@link fusedAttentionBlocks}).
 *
 * MUST: without `limit` (`EstimateOptions.maxStorageBufferBindingSize`) the fusion is planned with
 * the WebGPU core default, so fail loudly when the count could change with the device's granted
 * limit — dividing by the core default would let the estimate alone claim a count that no device
 * produces. A granted limit is at least the core default, so the count is the same on every device
 * in two cases only: ① the window's whole score S (the first bmm's output) fits in one block under
 * the core default ② the budget is at most the core default (the limit is then the budget itself on
 * every device).
 * The S bytes come from the step's own binds: its bind surface is `[q, kᵀ, mask, v]` with
 * `q [H, M, D]` and `kᵀ [H, D, N]` (the rule's match), so S `[H, M, N]` is `H·M·N·4` bytes.
 */
const assertRowBlockWindowCount = (
  step: FusedStep,
  shapes: ReadonlyMap<string, readonly number[]>,
  limit: number | undefined,
  budget: number | undefined,
): void => {
  if (limit !== undefined) return;
  const core = CORE_TRANSIENT_LIMITS.maxStorageBufferBindingSize;
  if (budget !== undefined && budget <= core) return;
  const [heads, queries] = shapeOf(shapes, step.binds[0]);
  const keys = shapeOf(shapes, step.binds[1])[2];
  const scoreBytes = heads * queries * keys * 4;
  if (scoreBytes <= core) return;
  throw new ExecutionError(
    `Estimate: row-block attention '${step.outputName}': the score S (${scoreBytes}B) does not fit in one block under the WebGPU core default binding limit (${core}B), so` +
      " options.maxStorageBufferBindingSize is needed (the row-block count changes with the device's granted" +
      " limit)",
  );
};

/**
 * The in-node temporaries and dispatch reads / writes of one fused attention op node (no states
 * field — ADR 0023) (ADR 0124 decision 7). It copies the allocation and dispatch order of execution
 * (`buildAttention` in recipe-builders/attention.ts):
 *
 * 1. i8a8 ①QK (`route.qk`): allocate `qq` / `qs` / `kq` / `ks`, two dispatches quantising q and k
 * 2. i8a8 ③PV (`route.pv`): allocate `vt` / `vq` / `vs`, two dispatches for v's permute and Vᵀ's
 *    quantisation
 * 3. Per row block, allocate S and the row statistics and release them after the three dispatches
 *    ①QK → ②row statistics → ③PV
 * 4. Release the quantisation temporaries at the end of the node (after the last ③PV)
 *
 * The online route (`route.online` — ADR 0132) replaces step 3 with one dispatch per row window
 * reading every quantisation temporary; it has no S and no row statistics. With an absorbed output
 * permute (`o`) those dispatches write the token-major output itself (the node's re-pointed output —
 * the same bytes); `o` on any other route fails loudly (`attentionHeadMajorCopies`, as in
 * execution).
 *
 * With absorbed permutes (`tokenMajor` — perf-ledger F-3 A4 / F-8) the quantisation dispatches read
 * the token-major inputs (same reads and writes), and the head-major copies of
 * `attentionHeadMajorCopies` come first (one dispatch each, before step 1) and live until the end of
 * the node, as in execution.
 *
 * MUST: take sizes and counts only from the same pure functions as execution (`attentionRoute`,
 * `attentionScoreElementBytes`, `planAttentionBlocks`, `planAttentionOnlineWindows`,
 * `attentionI8a8TempBytes`, `rowBlockLimit`).
 * The combination check is the same `fusedAttentionViolation`, and no number is returned for shapes
 * execution rejects.
 * NOTE: the handling when there is no binding limit (`limit` —
 * `EstimateOptions.maxStorageBufferBindingSize`) is {@link fusedAttentionBlocks} (only shapes whose
 * count does not depend on the device are counted).
 */
const fusedAttentionProgram = (
  node: NodePlan,
  reads: readonly TransientRef[],
  outputRefs: readonly TransientRef[],
  limit: number | undefined,
  knobs: TransientKnobs,
  tokenMajor: AttentionTokenMajor | undefined,
): { readonly temps: TransientTempSpec[]; readonly dispatches: TransientDispatchSpec[] } => {
  const [q, k, v] = attentionHeadMajorShapes(node.inputShapes, tokenMajor);
  const shape = { batch: q[0] * q[1], rows: q[2], cols: k[2], depth: q[3] };
  const where = `attention [${q.join(",")}] × [${k.join(",")}] × [${v.join(",")}]`;
  const seats = attentionSeats(knobs);
  const route = attentionRoute(seats, shape.depth, shape.cols, knobs.attentionDevice);
  const [qRef, kRef, vRef, maskRef] = reads;
  const violation = fusedAttentionViolation(
    where,
    { heads: q[1], kvHeads: k[1], depth: shape.depth, cols: shape.cols },
    {
      i8a8: seats.attentionCompute === "a8",
      mask: maskRef !== undefined,
      band: attentionBand(node.node.attrs, where) !== undefined,
      route,
    },
  );
  if (violation !== undefined) throw new ExecutionError(violation);
  const temps: TransientTempSpec[] = [];
  const dispatches: TransientDispatchSpec[] = [];
  const alloc = (byteLength: number, releaseAfter: number): TransientRef => {
    temps.push({ byteLength, allocBefore: dispatches.length, releaseAfter });
    return { kind: "temp", id: temps.length - 1 };
  };
  // The Vᵀ key-axis form is the online route's (the profile's choice through the device facts); ③PV's
  // i8a8 reads only the whole form
  const quantized = attentionI8a8TempBytes(
    shape,
    route.online === undefined ? "whole" : route.keyWords,
  );
  // The i8a8 quantisation of ①QK (q and k) and of ③PV (v's permute and Vᵀ), alive until `last`.
  const quantizeQk = (last: number) => {
    const refs = {
      qq: alloc(quantized.qk.qq, last),
      qs: alloc(quantized.qk.qs, last),
      kq: alloc(quantized.qk.kq, last),
      ks: alloc(quantized.qk.ks, last),
    };
    dispatches.push({ reads: [qRef], writes: [refs.qq, refs.qs] });
    dispatches.push({ reads: [kRef], writes: [refs.kq, refs.ks] });
    return refs;
  };
  const quantizePv = (last: number) => {
    const refs = {
      vt: alloc(quantized.pv.vt, last),
      vq: alloc(quantized.pv.vq, last),
      vs: alloc(quantized.pv.vs, last),
    };
    dispatches.push({ reads: [vRef], writes: [refs.vt] });
    dispatches.push({ reads: [refs.vt], writes: [refs.vq, refs.vs] });
    return refs;
  };
  if (route.online !== undefined) {
    // The online kernel (ADR 0132): the four quantisation dispatches, then one dispatch per row
    // window reading all of them — no S and no row statistics exist.
    const windows = planAttentionOnlineWindows(shape.rows, shape);
    const last = 4 + windows.length - 1;
    const qk = quantizeQk(last);
    const pv = quantizePv(last);
    dispatches.push(
      ...windows.map(() => ({
        reads: [qk.qq, qk.kq, pv.vq, qk.qs, qk.ks, pv.vs],
        writes: outputRefs,
      })),
    );
    return { temps, dispatches };
  }
  const blocks = fusedAttentionBlocks(
    { ...shape, scoreBytes: attentionScoreElementBytes(seats.attentionCompute, route) },
    limit,
    knobs.attentionRowBlockMaxBytes,
    where,
  );
  const qkI8a8 = route.qk === "i8a8";
  const pvI8a8 = route.pv === "i8a8";
  const copies = attentionHeadMajorCopies(tokenMajor, route, node.inputShapes, where);
  const inputCopies = [copies.q, copies.k, copies.v];
  const last =
    inputCopies.filter((bytes) => bytes !== undefined).length +
    (qkI8a8 ? 2 : 0) +
    (pvI8a8 ? 2 : 0) +
    blocks.length * 3 -
    1;
  // The head-major copies of the token-major inputs the stages read as stored (before them).
  const [qOperand, kOperand, vOperand] = [qRef, kRef, vRef].map((ref, slot) => {
    const bytes = inputCopies[slot];
    if (bytes === undefined) return ref;
    const copy = alloc(bytes, last);
    dispatches.push({ reads: [ref], writes: [copy] });
    return copy;
  });
  const qk = qkI8a8 ? quantizeQk(last) : undefined;
  const pv = pvI8a8 ? quantizePv(last) : undefined;
  for (const block of blocks) {
    const end = dispatches.length + 2;
    const scores = alloc(block.scoreBytes, end);
    const rowStats = alloc(block.statsBytes, end);
    dispatches.push({
      reads:
        qk === undefined
          ? maskRef === undefined
            ? [qOperand, kOperand]
            : [qOperand, kOperand, maskRef]
          : [qk.qq, qk.kq, qk.qs, qk.ks],
      writes: [scores],
    });
    dispatches.push({ reads: [scores], writes: [rowStats] });
    dispatches.push({
      reads: pv === undefined ? [scores, vOperand, rowStats] : [scores, pv.vq, rowStats, pv.vs],
      writes: outputRefs,
    });
  }
  return { temps, dispatches };
};

/** A plain node step of the fusion plan. */
type NodeStep = Extract<ExecStep, { readonly kind: "node" }>;

/**
 * The dispatch program execution builds for a linear (`linearProgramFor` in linear-program.ts — the
 * one `buildLinear` emits), from the one selection it builds from (`resolveLinearStrategy` in
 * linear-strategies.ts), asked with the Session's linear seat (the fusion facts' knobs, and the
 * private split-K key) and the storage and i4 group length of the weight slot from the residency
 * plan (`plannedResidentWeights`). Its temporaries are the linear's node temporaries: the i8a8
 * path's quantized activations and scales, the split-K GEMM's partial sums.
 * MUST: built only for a strategy whose program holds temporaries (`linearChoiceHoldsTemps`) — the
 * estimate reads nothing else of it, so a single-dispatch linear is counted as a plain one without
 * its program, and the estimate does not take on that program's refusals.
 *
 * The pairing and the folded producer are not passed: the strategies they select need linearCompute
 * `"f32"` (and no temporaries), and a folded producer is declared only for a linear that is on the
 * i8a8 path already, where it changes the quantize step's kernel and not its temporaries. The
 * program's kernels are built for the default profile (an estimate has no adapter); no temporary's
 * size depends on the geometry. An `i4f16` weight is `expert_linear`'s alone (the planner admits it
 * nowhere else), so it is read as not integer here. A linear the selection refuses (i2 residency
 * under `"a8"` or `"f16"`, i8 and i4 residency under `"f16"` — w8a16 / w4a16) has no program here
 * and is counted as a plain one: the estimate returns a number, and the Session fails at its first
 * run. A program with temporaries that execution refuses to build fails here with execution's class
 * and message: an i8a8 per-channel weight whose `k` passes the i32 reduction guard
 * (`ExecutionError`), a split-K linear whose `m · k`, `n · k` or partial sums pass u32
 * (`CodegenError`).
 * NOTE: a borrowed weight (`seat: "shared"`) is absent from the plan — its storage is the lender's —
 * so its linear is counted as a plain one ({@link AdmissionReport.unaccounted}).
 */
const linearNodeProgram = (node: NodePlan, knobs: TransientKnobs): LinearProgram | undefined => {
  if (node.contract.kind !== "linear") return undefined;
  const slot = WEIGHT_SLOTS.get(node.node.op);
  const resident =
    slot === undefined ? undefined : knobs.fusion.residentWeights.get(node.node.ins[slot]);
  const weightStorage =
    resident === undefined || resident.storage === "i4f16" ? "f32" : resident.storage;
  const groupSize = resident?.storage === "i4" ? resident.groupSize : undefined;
  const resolution = resolveLinearStrategy({
    plan: node,
    weightStorage,
    groupSize,
    knobs: { ...linearKnobsOf(knobs.fusion.knobs), linearSplitK: knobs.linearSplitK },
    linearGemv: knobs.fusion.linearGemv,
    packed: undefined,
    prologue: undefined,
  });
  if ("refusal" in resolution || !linearChoiceHoldsTemps(resolution.choice)) return undefined;
  const [x, weight] = node.inputShapes;
  return linearProgramFor(resolution.choice, {
    x,
    weight,
    m: numel(x.slice(0, -1)),
    n: weight[0],
    k: weight[1],
    weightStorage,
    groupSize,
    packedScale: undefined,
    prologue: undefined,
    geometryProfile: DEFAULT_GEOMETRY_PROFILE,
    linearI8a8Dot: "emu",
  });
};

/**
 * The node temporaries and dispatches of a linear's program for the transient plan: each temporary
 * alive from the program's first dispatch to its last; a dispatch reads the linear's operands it
 * binds and the temporaries an earlier dispatch wrote, and writes the output and the temporaries it
 * binds first (the order rule of `LinearProgram.temps`). The weight's scale is resident and has no
 * slot.
 */
const linearProgramSteps = (
  program: LinearProgram,
  reads: readonly TransientRef[],
  outputRefs: readonly TransientRef[],
  temps: TransientTempSpec[],
  dispatches: TransientDispatchSpec[],
): void => {
  const last = program.dispatches.length - 1;
  const tempRefs = program.temps.map((byteLength): TransientRef => {
    temps.push({ byteLength, allocBefore: 0, releaseAfter: last });
    return { kind: "temp", id: temps.length - 1 };
  });
  const written = new Set<number>();
  for (const dispatch of program.dispatches) {
    const read: TransientRef[] = [];
    const write: TransientRef[] = [];
    for (const { operand } of dispatch.bindings) {
      if (operand === "weightScale") continue;
      if (operand === "out") write.push(...outputRefs);
      else if (operand === "x") read.push(reads[0]);
      else if (operand === "weight") read.push(reads[1]);
      else if (operand === "bias") read.push(reads[2]);
      else if (written.has(operand.temp)) read.push(tempRefs[operand.temp]);
      else {
        written.add(operand.temp);
        write.push(tempRefs[operand.temp]);
      }
    }
    dispatches.push({ reads: read, writes: write });
  }
};

/**
 * The allocation program of one node step (a plain node of the step list, re-pointed where it
 * absorbed its neighbours): its outputs from {@link stepOutputs} (an aliasing step allocates nothing
 * and issues no dispatch — `step.aliasesInput`, the decision execution reads), its in-node
 * temporaries and dispatches, and its release list from {@link stepReleases}.
 */
const nodeStepProgram = (
  step: NodeStep,
  bookkeeping: OutputBookkeeping,
  stateShapes: ReadonlyMap<string, readonly number[]> | undefined,
  limit: number | undefined,
  knobs: TransientKnobs,
): TransientStepSpec => {
  const { stateAttentionReduce, fullStateStorage, attentionRowBlockMaxBytes } = knobs;
  const { plan: node, tokenMajor, aliasesInput: isAlias } = step;
  // MUST: absorbed permutes reach only a fused attention (the same check as execution's
  // recipe-builder — counting another node with them would return a number for a plan execution
  // rejects).
  if (tokenMajor !== undefined && (node.contract.kind !== "attention" || isStateAttention(node))) {
    throw new ExecutionError(
      `Estimate: ${node.node.op} carries absorbed permutes (perf-ledger F-3 / F-8), which only a fused attention executes`,
    );
  }
  const reads: TransientRef[] = node.node.ins.map((name) => ({ kind: "value", name }));
  const outputRefs: TransientRef[] = node.outputs.map((out) => ({
    kind: "value",
    name: out.name,
  }));
  const linearProgram = linearNodeProgram(node, knobs);
  const temps: TransientTempSpec[] = [];
  const dispatches: TransientDispatchSpec[] = [];
  if (isStateAttention(node)) {
    // Copy the execution phase's 2 / 3 dispatches and temporary lifetimes per row block.
    // MUST: scores and stats (when not fused) are both allocated right before QK, in that order,
    // and both are released right after PV — the order of `buildStateAttention` /
    // `buildReadonlyStateAttention`. Allocating stats after QK gives the same plan only while no
    // release falls between QK and the statistics; the copy keeps execution's program instead.
    // The readonly variant (the borrower's cross-attention — ADR 0096; ins is q only) reads K/V
    // from external slots and has no k / v inputs for this step. Read references cover **only the
    // inputs that exist** (referencing a missing name would make the transient plan fail on an
    // undefined reference).
    const [q, k, v] = reads;
    // Execution rejects numeric variants × states form before taking temporaries (same test, same
    // message as execution).
    const [qShape, kShape] = node.inputShapes;
    const readonly = stateReadonly(node.node.attrs, `nodes (${node.node.op})`);
    const variantViolation = stateAttentionVariantViolation(
      readonly
        ? `attention (readonly) [${qShape.join(",")}]`
        : `attention (states) [${qShape.join(",")}] × [${kShape.join(",")}]`,
      readonly ? "readonly" : "states",
      attentionSeats(knobs),
    );
    if (variantViolation !== undefined) throw new ExecutionError(variantViolation);
    const blocks = stateAttentionTemps(
      node,
      stateShapes,
      limit,
      attentionRowBlockMaxBytes,
      stateAttentionReduce,
      fullStateStorage,
    );
    for (const temp of blocks) {
      const base = dispatches.length;
      const fused = temp.statsBytes === 0;
      const last = base + (fused ? 1 : 2);
      const scores: TransientRef = { kind: "temp", id: temps.length };
      temps.push({ byteLength: temp.scoreBytes, allocBefore: base, releaseAfter: last });
      dispatches.push({ reads: k === undefined ? [q] : [q, k], writes: [scores] });
      if (fused) {
        dispatches.push({ reads: v === undefined ? [scores] : [scores, v], writes: outputRefs });
      } else {
        const stats: TransientRef = { kind: "temp", id: temps.length };
        temps.push({ byteLength: temp.statsBytes, allocBefore: base, releaseAfter: last });
        dispatches.push({ reads: [scores], writes: [stats] });
        dispatches.push({
          reads: v === undefined ? [scores, stats] : [scores, stats, v],
          writes: outputRefs,
        });
      }
    }
  } else if (node.contract.kind === "attention") {
    // In-node temporaries of a fused attention op (no states field): S, row statistics, i8a8
    // quantisation temporaries.
    const program = fusedAttentionProgram(node, reads, outputRefs, limit, knobs, tokenMajor);
    temps.push(...program.temps);
    dispatches.push(...program.dispatches);
  } else if (node.contract.kind === "groupNorm") {
    // The two in-node temporaries of group_norm (partial sums, per-row mean / rstd) over its
    // five dispatches, with the lifetimes `buildGroupNorm` declares (the same layout function
    // — kernels/group-norm.ts).
    const { groups } = groupNormAttrs(node.node.attrs, `nodes (${node.node.op})`);
    const bytes = groupNormTempBytes(groupNormLayout(node.outputs[0].shape, groups));
    const partials: TransientRef = { kind: "temp", id: temps.length };
    const stats: TransientRef = { kind: "temp", id: temps.length + 1 };
    temps.push({ byteLength: bytes.partials, allocBefore: 0, releaseAfter: 3 });
    temps.push({ byteLength: bytes.stats, allocBefore: 0, releaseAfter: 4 });
    const [x] = reads;
    for (let pass = 0; pass < 2; pass += 1) {
      dispatches.push({ reads: [x, stats], writes: [partials] });
      dispatches.push({ reads: [partials], writes: [stats] });
    }
    dispatches.push({ reads: [x, stats, ...reads.slice(1)], writes: outputRefs });
  } else if (linearProgram !== undefined && linearProgram.temps.length > 0) {
    // A linear whose program holds node temporaries, as execution emits it. The i8a8 path:
    // ① quantize reads the input (a folded producer's input with a prologue — the re-pointed plan)
    // and writes `xq` and `xs`; ② the GEMM reads `xq`, the weight, the bias and `xs` and writes the
    // output. The split-K GEMM: the partial pass reads the input and the weight and writes the
    // partial sums; the combine reads them and the bias and writes the output. The temporaries are
    // released after the last dispatch.
    linearProgramSteps(linearProgram, reads, outputRefs, temps, dispatches);
  } else if (!isAlias && selectionSplitTempBytes(node) > 0) {
    // Reduce from the partial maxima to the smallest index. topk's merge also reads the value
    // bits of the original input.
    const partial: TransientRef = { kind: "temp", id: temps.length };
    temps.push({
      byteLength: selectionSplitTempBytes(node),
      allocBefore: 0,
      releaseAfter: 1,
    });
    dispatches.push({ reads, writes: [partial] });
    dispatches.push({
      reads: node.node.op === "topk" ? [partial, ...reads] : [partial],
      writes: outputRefs,
    });
  } else if (!isAlias) {
    dispatches.push({ reads, writes: outputRefs });
  }
  // Aliases consume their input too (counted in `uses`), so every node releases its inputs with
  // repeats.
  return {
    outputs: transientOutputs(step, bookkeeping),
    temps,
    dispatches,
    releases: stepReleases(step),
  };
};

/**
 * Counts the GPU bytes of intermediate buffers (node outputs and node / fused-step temporaries) with
 * **the same planning function** as execution (ADR 0093 decision 4 — sharing {@link planTransients};
 * meets ADR 0070 decision 5's "the same rule as execution" by sharing the function). Returns the sum
 * of regions (`totalBytes`).
 *
 * MUST: build the allocation program from **the step list of the same fusion plan as execution**
 * ({@link planFusions} under `sessionFusionContext` on {@link EstimateFusionFacts}), in its order —
 * the order execution turns into recipes, deferred nodes (rmsNormRope — "Deferred nodes" in
 * fusion.ts) and in-window passthroughs where the list puts them. A fused step of any rule is
 * {@link fusedStepProgram} (the bookkeeping execution derives from fused-step-layout.ts); a node
 * step is {@link nodeStepProgram} on its plan — the re-pointed plan of a linear with a folded
 * producer (perf-ledger F-4) or of an attention with absorbed permutes (perf-ledger F-3 A4 / F-8),
 * whose absorbed nodes have no step — with whether it aliases taken from the step
 * ({@link stepOutputs}, as execution) and its release list from {@link stepReleases}.
 * Plain nodes' dispatches are approximated as one per node (reads = `ins`, writes = `outs`), giving
 * the usage-scope rule for separate regions the same counterparts in the same direction as the
 * execution phase. States-form attention and fused attention ops (no states field —
 * {@link fusedAttentionProgram}) copy the execution phase's three dispatches (①qk writes scores →
 * ②stats reads scores and writes row statistics → ③pv reads both and writes the output) per row
 * block — because the overlap between temporaries and the way regions split affect the sum (fused
 * attention also copies the i8a8 quantisation temporaries and dispatches — ADR 0124 decision 7).
 * MUST: plan with the same binding limit as the limit check of the allocation program (the
 * row-block count is decided only by this value and the budget — dividing by another value would
 * make the estimate alone count temporaries with a block count different from execution). The budget
 * is the knobs' `attentionRowBlockMaxBytes`, as in execution (ADR 0124 decision 7).
 * MUST: the planning function **lists every overrun** (actual slot size > binding limit) and fails
 * (ADR 0093 decision 5). The same check runs at the estimate's entry, so a shape where "this device
 * cannot bind the intermediates" returns no number and fails loudly. The check applies to the
 * buffers actually bound after fusion (one block's temporaries for row-block attention), not to
 * intermediates that fusion never materialises. The limit is `limit`
 * (`EstimateOptions.maxStorageBufferBindingSize` — the WebGPU core default when unspecified), and the
 * region limit is `maxBufferSize` (`EstimateOptions.maxBufferSize`). Only when the latter is
 * unspecified is it filled with the larger of the binding limit and the core default (binding limit
 * ≤ `maxBufferSize` is an invariant of the spec). The granted values passed in are used because
 * how the placement splits regions changes with the limit, and the sum would disagree with the execution
 * phase (which plans with the granted values) (ADR 0093 decision 4).
 * MUST: the bookkeeping unit is **the slot, not the value name** (an alias extends its root's live
 * range).
 *
 * @param shapes The resolved value shapes of the plan (`planGraph`).
 * @param roles The storage roles parsed so far in this estimate call, by pipeline key.
 */
const transientSlotBytes = (
  graph: IrGraph,
  nodes: readonly NodePlan[],
  shapes: ReadonlyMap<string, readonly number[]>,
  stateShapes: ReadonlyMap<string, readonly number[]> | undefined,
  limit: number | undefined,
  maxBufferSize: number | undefined,
  knobs: TransientKnobs,
  roles: Map<string, KernelRoles>,
): number => {
  const bookkeeping: OutputBookkeeping = {
    useCounts: countUses(graph),
    outputNames: new Set(graph.outputs),
  };
  const bindingLimit = limit ?? CORE_TRANSIENT_LIMITS.maxStorageBufferBindingSize;
  const { maxComputeWorkgroupsPerDimension, ...facts } = knobs.fusion;
  const { steps } = planFusions(
    nodes,
    sessionFusionContext({
      ...facts,
      ...bookkeeping,
      limits: { maxStorageBufferBindingSize: bindingLimit, maxComputeWorkgroupsPerDimension },
    }),
  );
  const program = steps.map((step): TransientStepSpec => {
    if (step.kind === "node") {
      return nodeStepProgram(step, bookkeeping, stateShapes, limit, knobs);
    }
    if (step.rule === "rowBlockAttention") {
      assertRowBlockWindowCount(step, shapes, limit, knobs.attentionRowBlockMaxBytes);
    }
    return fusedStepProgram(step, graph, bookkeeping, roles);
  });
  return planTransients(program, {
    maxBufferSize: maxBufferSize ?? Math.max(CORE_TRANSIENT_LIMITS.maxBufferSize, bindingLimit),
    maxStorageBufferBindingSize: bindingLimit,
    offsetAlignment: CORE_TRANSIENT_LIMITS.offsetAlignment,
  }).totalBytes;
};

/**
 * Estimates the memory one Session needs (ADR 0070 decision 5 — a pure function that needs neither
 * the GPU nor a device). `PreparedModel.estimate` calls this same function.
 *
 * It makes no decision: it returns only bytes per category and the list of what is not accounted
 * for. The final go / no-go check remains the out-of-memory errorScope, and execution does not stop
 * when this estimate is exceeded.
 *
 * It is also **the per-graph estimate entry**: a caller that has finished loading and let go of the
 * initializer bytes (the models pipelines discard the `PreparedModel` and keep only the `IrGraph`)
 * passes the graph it holds, the plan from `planWeightResidency(graph)` and `{capacity,
 * chunkLength}` in `options.generation`, and gets the same {@link AdmissionReport}.
 *
 * MUST: **a caller that has the residency plan passes it** (`PreparedModel` computes it once at
 * prepare time and shares it with construction). Rebuilding a plan other than the one used for
 * construction would bring back the form where "the residency classes used for the estimate" and
 * "the ones actually uploaded" may be different computation results.
 * A caller without it (a models pipeline that discards the `PreparedModel` and keeps only the
 * `IrGraph`) may compute it with `planWeightResidency(graph)` — for the same graph the plan is the
 * same pure function, so the residency classes cannot disagree (exactly why `mod.ts` exposes these
 * two functions).
 *
 * MUST: take the `graph` passed in from `PreparedModel.graph` (a validated graph that passed the
 * same checks as construction — the capability check and the contract checks). The checks below
 * run inside this function, but `planWeightResidency(graph)` runs **earlier**, during argument
 * evaluation, so with an unvalidated graph the inside of the residency plan (the conv1d attrs and
 * payload length checks) fails first and the failure message does not name `nodes[i] (op)` (failing
 * loudly itself is preserved).
 *
 * @param options.bindings symbolic dimensions on the graph-input side (the same bindings passed to a
 *   run). A shape that needs an unbound symbol fails loudly. Only the symbols of the physical chunk
 *   rows `M` are **not accepted here** (their binding points are `options.generation.chunkLength`
 *   and the decode shape's 1 — {@link planBindings}).
 * @param options.generation the spec of the `GenerationContext` to estimate. When omitted,
 *   `resident.stateBytes` is 0 and there is one scenario, `"run"` (it cannot be omitted for
 *   states-form graphs — the plan of the intermediate peak requires the slots' resolved shapes).
 *   When given, there are two scenarios, `"prefill"` / `"decode"`, and `generation.scenarios`
 *   follows them in declaration order ({@link AdmissionScenarioSpec}). The shapes of
 *   `generation.chunkBuckets` are not listed as scenarios and enter only the maximum of
 *   {@link AdmissionReport.peakAccountedBytes}.
 * @param options.maxStorageBufferBindingSize the device's granted limit. Required for graphs with
 *   states-form attention (the row-block count of the in-node temporaries depends on it alone). Also
 *   required for fused attention ops whose count depends on the binding limit (shapes that do not
 *   fit in one block under the WebGPU core default and whose budget is not at most the core
 *   default). Also used as the binding limit of intermediate placement for every graph (the WebGPU
 *   core default when unspecified).
 * @param options.planBackingBudgetBytes the slot-backing keep budget (the same value as
 *   `SessionOptions`). It becomes one term of {@link AdmissionReport.peakAccountedBytes}.
 * @param options.attentionRowBlockMaxBytes the budget per row-block temporary (the same value as
 *   `SessionOptions` — ADR 0124). The row-block count is decided by the same derivation as
 *   execution, and a budget smaller than a single row fails loudly with the same message as
 *   execution (the way to learn of a budget violation before the weights are loaded).
 * @param options.linearCompute the execution form of linear (the same value as `SessionOptions`).
 *   With `"a8"` a producer folded into an i8a8 linear (perf-ledger F-4) is not counted, and an
 *   i8a8 linear's quantized activations and scales are, as in execution.
 */
export const estimateGraphMemory = (
  graph: IrGraph,
  residency: ReadonlyMap<string, WeightResidency>,
  options: EstimateOptions,
): AdmissionReport => {
  // MUST: run **the same checks** as the real construction (`createSessionFromContainer`) first
  // (before the estimate body — the caller has already computed the residency plan `residency`, so
  // only callers going through `PreparedModel`, or passing the validated `PreparedModel.graph`,
  // guarantee the order "check, then plan").
  // Returning an estimate for a configuration that cannot be built would let the estimator alone
  // claim a plausible total for a model with an unsupported storage dtype or op (e.g. a storage
  // dtype in the IR vocabulary but missing from RUNTIME_SUPPORT makes Session construction always
  // fail — `bf16` was such a case until ADR 0131 added it). Sharing the checks also closes the gap
  // when the vocabulary grows.
  // NOTE: this is a capability check, not a comparison with the free side, so it does not violate
  // the "no comparison" rule of ADR 0070 decision 5 (it touches no GPU and stays a pure function).
  assertRuntimeSupport(graph, RUNTIME_SUPPORT);
  // Contracts that cannot be decided without the whole graph (the count and terminal position of
  // state_append, the Tmax shape, the static axes of slice / flip, cat's concatenation axis, the
  // inputs' semantic dtypes) also run at this point. `PreparedModel.estimate` thus runs them a
  // second time after construction, but both are pure, idempotent and cost one graph scan.
  validateGraphContracts(graph);
  // MUST: check the ranges here, regardless of the graph's shape. Checking only inside
  // stateAttentionTemps would silently accept -1 / 1.5 / NaN for graphs without states-form
  // attention.
  assertLimitOption("maxStorageBufferBindingSize", options.maxStorageBufferBindingSize);
  assertLimitOption("maxBufferSize", options.maxBufferSize);
  assertLimitOption("maxComputeWorkgroupsPerDimension", options.maxComputeWorkgroupsPerDimension);
  // MUST: check the budget's range **here** too (the same check as `createContainerSession` — ADR
  // 0095 decision 1). Placing it only where it is read (the peak below) would let the estimate alone
  // return numbers for a budget with which no Session can be built.
  const budgetBytes = options.planBackingBudgetBytes ?? DEFAULT_PLAN_BACKING_BUDGET_BYTES;
  if (!Number.isSafeInteger(budgetBytes) || budgetBytes < 0) {
    throw new ExecutionError(
      `options.planBackingBudgetBytes ${describeInputValue(
        budgetBytes,
      )} must be a non-negative safe integer`,
    );
  }
  // The budget per row-block temporary is checked at the same point with the same message (the
  // check of `sessionOptionsViolation` — ADR 0124 decision 5). It is checked even for graphs with no
  // row-block split (the location of the range check must not depend on the graph's shape).
  const attentionRowBlockMaxBytes = options.attentionRowBlockMaxBytes;
  if (
    attentionRowBlockMaxBytes !== undefined &&
    (!Number.isSafeInteger(attentionRowBlockMaxBytes) || attentionRowBlockMaxBytes < 1)
  ) {
    throw new ExecutionError(
      `options.attentionRowBlockMaxBytes ${describeInputValue(
        attentionRowBlockMaxBytes,
      )} must be a positive safe integer`,
    );
  }
  // The compute form of fused attention and the storage form of S go through the same check as
  // Session construction (spelling, the c16 × s16 pair) (ADR 0124 decision 7 — the estimate alone
  // returns no numbers for options with which no Session can be built).
  // The execution form of linear goes through the same check (it decides the linear prologue), and
  // so do the other knobs the fusion pass reads (types and combinations — before the pass reads
  // them).
  const seatViolation = sessionOptionsViolation({
    [REORDER_STRATEGIES]: options[REORDER_STRATEGIES],
    numerics: options.numerics,
    attentionCompute: options.attentionCompute,
    attentionScoreStorage: options.attentionScoreStorage,
    linearCompute: options.linearCompute,
    fullStateStorage: options.fullStateStorage,
    packedStaticQuantize: options.packedStaticQuantize,
    integerGemv: options.integerGemv,
  });
  if (seatViolation !== undefined) throw new ExecutionError(seatViolation);
  // The reduction form of states-form attention, by the derivation Session construction uses (the
  // level of `numerics`).
  const { stateAttentionReduce } = executionKnobDefaults({
    [REORDER_STRATEGIES]: options[REORDER_STRATEGIES],
    numerics: options.numerics,
  });
  // The device facts are checked here regardless of the graph's shape (the rule of
  // {@link assertLimitOption}), before the fusion pass reads them.
  // MUST: "none" without them fails loudly with this message whatever the graph — the route (and
  // with it whether S exists and whether the output permute is absorbed) depends on the device, and
  // assuming one would let the estimate claim temporaries the device does not produce (the same
  // reason as the binding-limit requirement of {@link stateAttentionTemps}). Any other seat never
  // reads the facts, so the stand-in passes. (The seats themselves are the fusion facts' knobs below
  // — `"none"` is never a default, so the option decides it.)
  const passedDevice = options.attentionDevice;
  if (passedDevice === undefined && options.attentionScoreStorage === "none") {
    throw new ExecutionError(
      "attentionScoreStorage 'none' needs options.attentionDevice" +
        " (the online kernel's route is decided by the device's subgroups and workgroup-storage limit)",
    );
  }
  if (passedDevice !== undefined) {
    if (typeof passedDevice.subgroups !== "boolean") {
      throw new ExecutionError(
        `options.attentionDevice.subgroups must be a boolean (${typeof passedDevice.subgroups})`,
      );
    }
    assertLimitOption(
      "attentionDevice.maxComputeWorkgroupStorageSize",
      passedDevice.maxComputeWorkgroupStorageSize,
    );
    // A misspelled form would size the quantised Vᵀ in N's form while the Session runs another
    const { onlineKeyWords } = passedDevice;
    if (onlineKeyWords !== undefined && onlineKeyWords !== "tiled") {
      throw new ExecutionError(
        `options.attentionDevice.onlineKeyWords must be "tiled" or absent (${JSON.stringify(onlineKeyWords)})`,
      );
    }
  }
  const attentionDevice = passedDevice ?? UNREAD_ATTENTION_DEVICE;
  const chunkDims = chunkRowDims(graph);
  const chunkSymbols = new Set(chunkDims.map((dim) => parseDim(dim).sym));
  const bindings = planBindings(graph, options.bindings, chunkSymbols);
  const fullStateStorage = options.fullStateStorage ?? "f32";
  const state = stateEstimate(graph, options.generation, options, fullStateStorage);
  // Under the expert cache: the pools in place of the expert weights, and the graph that also reads
  // every routed index back (the same plan as construction — expert-plan.ts).
  const experts =
    options.expertCache === undefined
      ? undefined
      : planExpertGraph(graph, residency, options.expertCache);
  const planned = experts?.graph ?? graph;
  // What the fusion pass plans under: the Session's rule list, knobs and weight facts, through the
  // functions Session construction and the executor use (`residency` is the plan the Session holds,
  // the pools' weights are the expert plan's).
  const fusion = estimateFusionFacts(residency, experts?.layers, options, attentionDevice);
  const counted = weightEstimate(experts?.residency ?? residency);
  const weights =
    experts === undefined
      ? counted
      : {
          ...counted,
          uncompressed:
            counted.uncompressed + experts.layers.length * toSizeClass(experts.tableBytes),
        };

  const chunkLength = options.generation?.chunkLength;
  if (chunkLength === undefined && chunkDims.length > 0) {
    // A graph with states-form nodes does not run without a GenerationContext (ADR 0066 decision 1).
    // Without failing here, it would fail in planGraph's dimension evaluation with the chunk symbol
    // unbound, as a DimError that does not name the binding point.
    throw new ExecutionError(
      `The physical chunk-row symbols M [${chunkDims.join(", ")}] can only be bound by options.generation.chunkLength` +
        " (a graph with states-form nodes needs a GenerationContext)",
    );
  }
  // Compute the two execution shapes of ADR 0066 decision 4 independently (the same graph,
  // differing only in chunk rows).
  const plans: [name: string, bindings: SymbolBindings][] =
    chunkLength === undefined
      ? [["run", bindings]]
      : [
          ["prefill", bindChunkRows(bindings, chunkDims, chunkLength, "prefill")],
          ["decode", bindChunkRows(bindings, chunkDims, 1, "decode")],
        ];
  // Shapes added by the caller (ADR 0096's verify run and the like) follow the existing two in
  // declaration order. The computation path is the same single one; only the physical chunk rows
  // and (if passed) the graph-input bindings change.
  const generation = options.generation;
  if (generation?.scenarios !== undefined) {
    // MUST: duplicate names fail loudly (the three reserved names + extra names among themselves).
    // With two entries of the same name, a caller looking up by name silently sees only the first.
    const taken = new Set<string>(["run", "prefill", "decode"] satisfies AdmissionScenarioName[]);
    for (const spec of generation.scenarios) {
      if (taken.has(spec.name)) {
        throw new ExecutionError(
          `Scenario name '${spec.name}' already exists (the reserved names are run / prefill / decode)`,
        );
      }
      taken.add(spec.name);
      // MUST: the range is `1..chunkLength` (the same bound as the `queryLength ≤ chunkLength`
      // contract — no estimate for a row count that does not fit the declared shape).
      if (
        !Number.isSafeInteger(spec.chunkLength) ||
        spec.chunkLength < 1 ||
        spec.chunkLength > generation.chunkLength
      ) {
        throw new ExecutionError(
          `Scenario '${spec.name}': physical chunk row count ${spec.chunkLength} is not an integer in ` +
            `1..${generation.chunkLength} (generation.chunkLength)`,
        );
      }
      // Override a copy of the default bindings, then run the same check as the existing two shapes
      // (`planBindings`).
      const base = planBindings(graph, { ...options.bindings, ...spec.bindings }, chunkSymbols);
      plans.push([spec.name, bindChunkRows(base, chunkDims, spec.chunkLength, spec.name)]);
    }
  }

  // The shapes of `chunkBuckets` (ADR 0066 addendum 10, buckets) are internal plans that enter only
  // the peak and are not listed among the public scenarios (the list callers look up by name does
  // not move — ADR 0095 addendum of 2026-10-10).
  // MUST: do not let the largest-M prefill shape alone represent the peak. The equal split into row
  // blocks (planRowBlocks) makes the shape with fewer rows use more temporaries at the boundary
  // where the block count changes from 1 to 2 (e.g. 128 MiB for one block of 32 rows vs about
  // 68 MiB for 33 rows in two blocks of 17 + 16), so the intermediates are not monotonic in M.
  // Computing every allowed physical row count and taking the maximum keeps the assumption intact
  // even if the split rule changes.
  const buckets: [name: string, bindings: SymbolBindings][] = (generation?.chunkBuckets ?? []).map(
    (rows) => {
      const name = `bucket ${rows}`;
      return [name, bindChunkRows(bindings, chunkDims, rows, name)];
    },
  );

  const allowedRows =
    generation === undefined
      ? undefined
      : allowedChunkRows(generation.chunkLength, generation.chunkBuckets ?? []);
  // The storage roles of the fused steps' kernels, parsed once per pipeline key for every scenario
  // of this call (local to the call — the module holds no state).
  const roles = new Map<string, KernelRoles>();
  const estimateScenario = ([name, scenarioBindings]: [
    name: string,
    bindings: SymbolBindings,
  ]): AdmissionScenario => {
    // MUST: a symbol that appears in both states and inputs has the same value at both binding
    // points (the estimate alone returns no normal value for a split a run rejects — ADR 0066
    // addendum 7). The resolved values change per scenario, so the check is per scenario too.
    if (state.bindings !== undefined) assertGenerationBindings(state.bindings, scenarioBindings);
    const plan = planGraph(graph, scenarioBindings, state.shapes);
    // MUST: match the resolved physical chunk rows against the same allowed set as the pre-run
    // check (the same single function — `assertChunkRowsAllowed`). A numerically fixed `M` or an
    // extra scenario's row count outside the set is always rejected by the run's first call, so the
    // estimate alone returns no normal value.
    if (allowedRows !== undefined) assertChunkRowsAllowed(stateChunkRows(plan.nodes), allowedRows);
    // Input buffers and output readback staging use the same floored formula (`#bindInput` /
    // `#activateBacking` / `#stageOutputs` in the executor — `Math.max(4, numel×4)` equals
    // toSizeClass).
    let ioBytes = 0;
    for (const spec of graph.inputs) {
      ioBytes += toSizeClass(numel(shapeOf(plan.shapes, spec.name)) * 4);
    }
    for (const name of planned.outputs) {
      ioBytes += toSizeClass(numel(shapeOf(plan.shapes, name)) * 4);
    }
    return {
      name,
      ioBytes,
      workspaceBytes: transientSlotBytes(
        planned,
        plan.nodes,
        plan.shapes,
        state.shapes,
        options.maxStorageBufferBindingSize,
        options.maxBufferSize,
        {
          stateAttentionReduce,
          fullStateStorage,
          attentionRowBlockMaxBytes,
          attentionDevice,
          fusion,
          linearSplitK:
            options[LINEAR_SPLIT_K] === true
              ? {
                  geometryProfile: DEFAULT_GEOMETRY_PROFILE,
                  maxStorageBufferBindingSize:
                    options.maxStorageBufferBindingSize ??
                    CORE_TRANSIENT_LIMITS.maxStorageBufferBindingSize,
                }
              : false,
        },
        roles,
      ),
    };
  };
  const scenarios = plans.map(estimateScenario);

  const weightBytes = weights.compressed + weights.uncompressed + weights.expanded;
  const peakScenarioBytes = Math.max(
    ...[...scenarios, ...buckets.map(estimateScenario)].map(
      (scenario) => scenario.ioBytes + scenario.workspaceBytes,
    ),
  );
  return {
    resident: {
      weights: {
        compressedBytes: weights.compressed,
        uncompressedBytes: weights.uncompressed,
        expandedBytes: weights.expanded,
        totalBytes: weightBytes,
      },
      stateBytes: state.bytes,
    },
    scenarios,
    planBackingBudgetBytes: budgetBytes,
    // The kept set never exceeds `max(budget, largest single backing)` (`#evictBackingsFor` in the
    // executor).
    peakAccountedBytes: weightBytes + state.bytes + Math.max(budgetBytes, peakScenarioBytes),
    unaccounted:
      experts === undefined
        ? UNACCOUNTED
        : experts.hostBytes === undefined
          ? EXPERT_UNACCOUNTED
          : EXPERT_HOST_UNACCOUNTED,
  };
};
