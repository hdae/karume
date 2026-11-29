/**
 * Whether a Session's numerics options can act on a graph — decided before any weight is read, from
 * the graph's declaration and its weight residency plan alone.
 *
 * For each named option a Session is given at a value other than its reference value, the check
 * returns how many ops of the graph the value selects a kernel for **at some binding** (its places)
 * and, when the graph cannot run the value at all, why (its refusal). A caller that admits options
 * before fetching weights rejects a value with a refusal, and a value without a place (it would
 * change nothing, silently).
 *
 * - **The same predicates as execution.** Every rule is read from the function the recipe builders,
 *   the fusion pass and the memory estimate call: `linearComputeViolation` and `linearTakesI8a8` for
 *   linear, `fusedAttentionViolation`, `stateAttentionVariantViolation` and the stage predicates of
 *   `attentionRoute` for attention, `conv3dTapMajorInitializers` for conv3d, the fusion pass's own
 *   pairing for the packed activations (`packedActivationPairs` and `packedActivationReader`, under
 *   the fusion context a Session builds), and `slotStateStorage` with `stateStorageDepthViolation`
 *   for the full state slots. Nothing here restates a rule.
 * - **Static facts only.** Op kinds, weight storage, n / k / group and the dimensions the
 *   declaration fixes. A dimension that is symbolic can take any value at some binding: the place
 *   counts where some value of it gives one, and a refusal that reads it is left to the first run
 *   (the rule "falls back silently at the binding of a given run" stays the run's). A refusal that
 *   the static dimensions decide is made here, wherever execution would make it: the attention
 *   guard on a static key length N among them.
 * - **The same on every device.** A predicate that reads a geometry profile (the packed pairing reads
 *   the profile's parallel GEMV rows) counts a place when the default profile or any built-in
 *   profile gives one, so no adapter accepts what another rejects. A profile a caller injects with
 *   `acquireGpu({ geometryProfile })` is not read.
 * - **A fusion adds no place and no refusal of its own.** The linear prologue (perf-ledger F-4) folds
 *   a producer only into a linear the selection sends to the i8a8 path and declines elsewhere; the
 *   packed pairing is the pass's ({@link packedPairing}).
 * - `numerics` is not judged: a level admits strategies and demands none
 *   (SPEC: docs/spec/numerics.md#the-declaration), and what it admits depends on the device's
 *   geometry profile. A reference value (`"f32"`, `false`) selects nothing and is not judged either.
 *
 * A borrowed weight (`seat: "shared"`) runs with its lender's resident record: its class (Session
 * construction refuses a lender whose class differs from the one the borrower expects) and the
 * conv3d w8a8 layout the lender's upload gave it. The rules read both from the lender's graph, which
 * the caller passes.
 *
 * NOTE: pure and device-free (no import touches the GPU). Exported from mod.ts as the admission check
 * of upper layers.
 */

import { attentionPvI8a8Eligible, attentionQkI8a8Eligible } from "../kernels/attention-i8a8.ts";
import { attentionOnlineI8a8Eligible } from "../kernels/attention-online-i8a8.ts";
import { DEFAULT_GEOMETRY_PROFILE, resolveGeometryProfile } from "../kernels/geometry-profile.ts";
import { BUILTIN_GEOMETRY_PROFILES } from "../kernels/geometry-profiles/index.ts";
import {
  isFloatStorage,
  LINEAR_GEMV_PARALLEL_MAX_ROWS,
  type LinearGemvChoices,
} from "../kernels/linear-gemv.ts";
import { attentionScoreUsesF16 } from "../kernels/score-storage.ts";
import { slotStateStorage, stateStorageDepthViolation } from "../kernels/state-storage.ts";
import type { IrDim, IrDtype, IrGraph, IrNode } from "../format/ir.ts";
import { attentionBand, stateReadonly } from "../ops/attrs.ts";
import {
  ATTENTION_OP,
  CONV3D_OP,
  LINEAR_OP,
  OpContractError,
  STATIC_QUANTIZE_OP,
} from "../ops/names.ts";
import { type AttentionSeats, attentionRoute, UNREAD_ATTENTION_DEVICE } from "./attention-route.ts";
import { packedActivationPairs, packedActivationReader, sessionFusionRules } from "./fusion.ts";
import { slidingSlotWindows } from "./generation-context.ts";
import { linearTakesI8a8 } from "./linear-route.ts";
import { linearComputeViolation, type LinearComputeFacts } from "./linear-strategies.ts";
import {
  conv3dTapMajorInitializers,
  countUses,
  ExecutionError,
  planGraph,
  resolveShape,
} from "./plan.ts";
import {
  fusedAttentionViolation,
  stateAttentionVariantViolation,
} from "./recipe-builders/attention.ts";
import {
  plannedResidentWeights,
  sessionFusionContext,
  type SessionFusionKnobs,
  sessionFusionKnobs,
  sharedOrPooledWeights,
} from "./session-fusion-context.ts";
import { executionKnobDefaults } from "./session-options-check.ts";
import type { SessionOptions } from "./session-types.ts";
import { CORE_TRANSIENT_LIMITS } from "./transient-plan.ts";
import { planWeightResidency, type WeightResidency } from "./weight-residency.ts";

/** The options the check judges: the named approximations of `SessionOptions`. */
export type ApplicabilityKey =
  | "linearCompute"
  | "convCompute"
  | "attentionCompute"
  | "attentionScoreStorage"
  | "fullStateStorage"
  | "packedStaticQuantize"
  | "integerGemv";

/** The judgement of one option at one value on one graph. */
export type OptionApplicability = {
  readonly key: ApplicabilityKey;
  readonly value: string | boolean;
  /** The ops the value selects a kernel for at some binding (0: none at any binding). */
  readonly places: number;
  /**
   * Why the graph cannot run the value at all, at any binding, or why its places cannot be read (a
   * binding the packed pairing is planned at that the planner refuses). Absent: it can.
   */
  readonly refusal?: string;
};

/**
 * How many values a symbolic dimension is tried at (1 to this). The predicates read a dimension
 * modulo 4 or 64, its sign, or a bound of 128 (the online kernel's head depth), so these cover every
 * value they tell apart.
 */
const SYMBOLIC_SAMPLES = 128;

/** A declared dimension as a number, `undefined` when it is symbolic. */
const staticDim = (dim: IrDim | undefined): number | undefined =>
  typeof dim === "number" ? dim : undefined;

/**
 * The values a declared dimension takes at some binding: itself, or the samples (the device report
 * of device-report.ts reads a symbolic dimension the same way).
 */
export const dimValues = (dim: IrDim | undefined): readonly number[] =>
  typeof dim === "number"
    ? [dim]
    : Array.from({ length: SYMBOLIC_SAMPLES }, (_, index) => index + 1);

/** The GEMV choices of the default profile and of every built-in one. */
const gemvChoicesOfEveryProfile = (): readonly LinearGemvChoices[] => [
  DEFAULT_GEOMETRY_PROFILE.linearGemv,
  ...BUILTIN_GEOMETRY_PROFILES.map((profile) => resolveGeometryProfile(profile).linearGemv),
];

/**
 * The residency plan with each borrowed initializer in its lender's class (a borrowed initializer
 * has its lender's name; `lender` is the lender's plan). MUST: a borrowed initializer without a
 * class of its own there fails loudly — judged as f32, a borrower that runs a8 on its lender's i8
 * weights would report no place.
 */
const withLenderClasses = (
  residency: ReadonlyMap<string, WeightResidency>,
  lender: ReadonlyMap<string, WeightResidency> | undefined,
): ReadonlyMap<string, WeightResidency> =>
  new Map(
    [...residency].map(([name, planned]): [string, WeightResidency] => {
      if (planned.seat !== "shared") return [name, planned];
      const lent = lender?.get(name);
      if (lent === undefined || lent.seat === "shared") {
        throw new ExecutionError(
          `initializer '${name}' is borrowed (shared), and ${
            lent === undefined ? "no lender graph declares it" : "the lender graph borrows it too"
          } (pass the graph that owns it)`,
        );
      }
      return [name, lent];
    }),
  );

/** One linear node as the rules read it. */
type LinearSite = {
  /** `[x] × [weight]` with the declared dimensions. */
  readonly operands: string;
  /** Its weight's storage (a borrowed one's is its lender's). */
  readonly weight: LinearComputeFacts;
};

/** One attention node as the rules read it. */
export type AttentionSite = {
  readonly where: string;
  readonly form: "fused" | "states" | "readonly";
  readonly heads: IrDim | undefined;
  readonly kvHeads: IrDim | undefined;
  readonly depth: IrDim | undefined;
  readonly cols: IrDim | undefined;
  readonly mask: boolean;
  readonly band: boolean;
};

/** A value `graph` declares (an input, or a value of the graph): its dtype and shape. */
const declaredOf = (
  graph: IrGraph,
  name: string,
): { readonly dtype: IrDtype; readonly shape: readonly IrDim[] } => {
  const input = graph.inputs.find((spec) => spec.name === name);
  return input ?? graph.values[name];
};

/** A declared value's shape as the refusals name it (`[1,M,256]`). */
const shapeTextOf = (graph: IrGraph, name: string): string =>
  `[${declaredOf(graph, name).shape.join(",")}]`;

/**
 * The attention nodes of `graph` as the rules read them, in graph order, from the declaration
 * alone: the form (fused, states or readonly), the head counts, the head depth D, the key length N
 * of a fused one, its mask and band. The applicability judgements below and the device report
 * (device-report.ts) read the same sites.
 */
export const attentionSites = (graph: IrGraph): readonly AttentionSite[] =>
  graph.nodes
    .filter((node) => node.op === ATTENTION_OP)
    .map((node) => {
      const where = `nodes (${node.op})`;
      const shapeText = (name: string): string => shapeTextOf(graph, name);
      const fused = Object.keys(node.states).length === 0;
      const q = declaredOf(graph, node.ins[0]).shape;
      const k = fused ? declaredOf(graph, node.ins[1]).shape : undefined;
      const readonly = !fused && stateReadonly(node.attrs, where);
      return {
        where: fused
          ? `attention ${node.ins.slice(0, 3).map(shapeText).join(" × ")}`
          : readonly
            ? `attention (readonly) ${shapeText(node.ins[0])}`
            : `attention (states) ${shapeText(node.ins[0])} × ${shapeText(node.ins[1])}`,
        form: fused ? "fused" : readonly ? "readonly" : "states",
        heads: q[1],
        kvHeads: k?.[1],
        depth: q[3],
        cols: k?.[2],
        mask: fused && node.ins.length >= 4,
        band: fused && attentionBand(node.attrs, where) !== undefined,
      };
    });

/** The graph facts every judgement reads, gathered once. */
type GraphFacts = {
  readonly graph: IrGraph;
  /** The residency plan as declared (borrowed weights as `shared`). */
  readonly residency: ReadonlyMap<string, WeightResidency>;
  /** The residency plan with the borrowed weights in their lender's classes. */
  readonly classes: ReadonlyMap<string, WeightResidency>;
  readonly linears: readonly LinearSite[];
  readonly attentions: readonly AttentionSite[];
  /** The conv3d nodes whose weight the w8a8 kernel takes (reordered at upload under `"a8"`). */
  readonly conv3dW8a8: number;
};

const graphFacts = (
  graph: IrGraph,
  residency: ReadonlyMap<string, WeightResidency>,
  lender: IrGraph | undefined,
): GraphFacts => {
  const declared = (name: string) => declaredOf(graph, name);
  const classes = withLenderClasses(
    residency,
    lender === undefined ? undefined : planWeightResidency(lender),
  );
  const resident = plannedResidentWeights(classes);
  const storageOf = (name: string): LinearComputeFacts["weightStorage"] => {
    const weight = resident.get(name);
    if (weight === undefined || weight.storage === "i4f16") return "f32";
    return weight.storage;
  };
  const groupOf = (name: string): number | undefined => {
    const weight = resident.get(name);
    return weight?.storage === "i4" ? weight.groupSize : undefined;
  };
  const shapeText = (name: string): string => shapeTextOf(graph, name);
  // A borrowed weight is in the w8a8 layout when its lender's upload reordered it.
  const lent = lender === undefined ? new Set<string>() : conv3dTapMajorInitializers(lender);
  const own = conv3dTapMajorInitializers(graph);
  const tapMajor = (name: string): boolean =>
    residency.get(name)?.seat === "shared" ? lent.has(name) : own.has(name);
  const linears: LinearSite[] = [];
  let conv3dW8a8 = 0;
  for (const node of graph.nodes) {
    if (node.op === LINEAR_OP) {
      const [n, k] = declared(node.ins[1]).shape.map(Number);
      linears.push({
        operands: `${shapeText(node.ins[0])} × ${shapeText(node.ins[1])}`,
        weight: { weightStorage: storageOf(node.ins[1]), groupSize: groupOf(node.ins[1]), n, k },
      });
    } else if (node.op === CONV3D_OP) {
      const weight = node.ins[1];
      if (tapMajor(weight) && storageOf(weight) === "i8") conv3dW8a8 += 1;
    }
  }
  return {
    graph,
    residency,
    classes,
    linears,
    attentions: attentionSites(graph),
    conv3dW8a8,
  };
};

/** The first refusal of a list (sites in graph order). */
const firstRefusal = (refusals: readonly (string | undefined)[]): string | undefined =>
  refusals.find((refusal) => refusal !== undefined);

const judged = (
  key: ApplicabilityKey,
  value: string | boolean,
  places: number,
  refusal: string | undefined,
): OptionApplicability => ({ key, value, places, ...(refusal === undefined ? {} : { refusal }) });

/** `linearCompute` `"a8"` / `"f16"`: the linears it moves, and the weights it cannot run with. */
const linearComputeApplicability = (
  facts: GraphFacts,
  compute: "a8" | "f16",
): OptionApplicability => {
  const refusal = firstRefusal(
    facts.linears.map((site) => linearComputeViolation(site.operands, site.weight, compute)),
  );
  const places = facts.linears.filter(({ weight }) =>
    compute === "a8"
      ? linearTakesI8a8(compute, weight.weightStorage, weight.k)
      : isFloatStorage(weight.weightStorage),
  ).length;
  return judged("linearCompute", compute, places, refusal);
};

/**
 * The states-form refusal of one seat, for the attentions that have that form. Each option is judged
 * on a seat with the other attention option at f32, so a refusal names the option it is about.
 */
const stateFormRefusal = (facts: GraphFacts, seats: AttentionSeats): string | undefined =>
  firstRefusal(
    facts.attentions.map((site) =>
      site.form === "fused"
        ? undefined
        : stateAttentionVariantViolation(site.where, site.form, seats),
    ),
  );

/** Whether `predicate` holds at some binding of the two declared dimensions. */
const atSomeBinding = (
  depth: IrDim | undefined,
  cols: IrDim | undefined,
  predicate: (depth: number, cols: number) => boolean,
): boolean => dimValues(depth).some((d) => dimValues(cols).some((n) => predicate(d, n)));

/** The a8 seat with S in f32 — a seat on which `attentionRoute` reads no device fact. */
const A8_SEAT: AttentionSeats = { attentionCompute: "a8", attentionScoreStorage: "f32" };

/**
 * `attentionCompute` `"a8"` / `"f16"`: the fused attentions it moves, and the forms and shapes it
 * cannot run with.
 *
 * Under `"a8"` an attention is a place where ①QK or ③PV takes the i8a8 stage at some binding (the
 * stage predicates of `attentionRoute`). The combination guard of fused attention is asked with the
 * requested mode and the static dimensions; the reduction guards (the head depth D and the key
 * length N) read the route of the static ones (a seat with S in f32, on which `attentionRoute` reads
 * no device fact), so a static N past the guard is refused here as at the first run.
 */
const attentionComputeApplicability = (
  facts: GraphFacts,
  compute: "a8" | "f16",
): OptionApplicability => {
  const fused = facts.attentions.filter((site) => site.form === "fused");
  const places =
    compute === "f16"
      ? fused.length
      : fused.filter((site) =>
          atSomeBinding(
            site.depth,
            site.cols,
            (d, n) => attentionQkI8a8Eligible(d) || attentionPvI8a8Eligible(n),
          ),
        ).length;
  const shapeRefusal =
    compute !== "a8"
      ? undefined
      : firstRefusal(
          fused.map((site) => {
            const depth = staticDim(site.depth);
            const cols = staticDim(site.cols);
            return fusedAttentionViolation(
              site.where,
              { heads: staticDim(site.heads), kvHeads: staticDim(site.kvHeads), depth, cols },
              {
                i8a8: true,
                mask: site.mask,
                band: site.band,
                // A dimension that is symbolic is not read by its guard, whatever the route says.
                route: attentionRoute(A8_SEAT, depth ?? 0, cols ?? 0, UNREAD_ATTENTION_DEVICE),
              },
            );
          }),
        );
  return judged(
    "attentionCompute",
    compute,
    places,
    firstRefusal([
      stateFormRefusal(facts, { attentionCompute: compute, attentionScoreStorage: "f32" }),
      shapeRefusal,
    ]),
  );
};

/**
 * `attentionScoreStorage` `"f16"` / `"none"`: the fused attentions whose S it stores in f16 or never
 * stores (the online kernel, a place where its shape condition holds at some binding — the device
 * decides between its forms and the fallback, so a device is not consulted), and the forms it cannot
 * run with. The guards of the a8 compute it requires are `attentionCompute`'s.
 */
const scoreStorageApplicability = (
  facts: GraphFacts,
  storage: "f16" | "none",
): OptionApplicability => {
  const eligible = storage === "f16" ? attentionScoreUsesF16 : attentionOnlineI8a8Eligible;
  const places = facts.attentions.filter(
    (site) => site.form === "fused" && atSomeBinding(site.depth, site.cols, eligible),
  ).length;
  return judged(
    "attentionScoreStorage",
    storage,
    places,
    stateFormRefusal(facts, { attentionCompute: "f32", attentionScoreStorage: storage }),
  );
};

/**
 * `fullStateStorage` `"f16"`: the full slots the Session allocates (a sliding slot stays f32, a
 * borrowed one is the lender's), and a slot whose static depth the f16 storage cannot hold.
 */
const fullStateStorageApplicability = (facts: GraphFacts): OptionApplicability => {
  const sliding = slidingSlotWindows(facts.graph);
  const slots = Object.entries(facts.graph.states).filter(
    ([name, slot]) => !slot.external && slotStateStorage("f16", sliding.has(name)) === "f16",
  );
  const refusal = firstRefusal(
    slots.map(([name, slot]) => {
      const depth = staticDim(slot.shape[slot.shape.length - 1]);
      return depth === undefined
        ? undefined
        : stateStorageDepthViolation(`state '${name}'`, depth, "f16");
    }),
  );
  return judged("fullStateStorage", "f16", slots.length, refusal);
};

/**
 * The bindings the packed pairing is planned at: every symbol at one value from 1 to
 * `LINEAR_GEMV_PARALLEL_MAX_ROWS` (the rows the parallel GEMV and its packed form serve), except a
 * symbol that is the whole last dimension of a linear's activation, which takes that linear's k —
 * the weight's static dimension fixes it at every binding a run can have.
 */
const pairingBindings = (graph: IrGraph): readonly Readonly<Record<string, number>>[] => {
  const symbols = new Set(graph.symbols);
  const fixed = new Map<string, number>();
  for (const node of graph.nodes) {
    if (node.op !== LINEAR_OP) continue;
    const x = (graph.inputs.find((spec) => spec.name === node.ins[0]) ?? graph.values[node.ins[0]])
      .shape;
    const last = x[x.length - 1];
    if (typeof last === "string" && symbols.has(last) && !fixed.has(last)) {
      fixed.set(last, Number(graph.values[node.ins[1]].shape[1]));
    }
  }
  return Array.from({ length: LINEAR_GEMV_PARALLEL_MAX_ROWS }, (_, index) =>
    Object.fromEntries(graph.symbols.map((symbol) => [symbol, fixed.get(symbol) ?? index + 1])),
  );
};

/** The device limits the pairing is planned under: the WebGPU core binding limit, no grid cap. */
const PAIRING_LIMITS = {
  maxStorageBufferBindingSize: CORE_TRANSIENT_LIMITS.maxStorageBufferBindingSize,
  maxComputeWorkgroupsPerDimension: Number.MAX_SAFE_INTEGER,
} as const;

/** The packed pairing of one graph under one set of fusion knobs ({@link packedPairing}). */
type Pairing = {
  readonly pairs: number;
  readonly integerLinears: number;
  readonly refusal?: string;
};

/** The plan of a graph at one pairing binding, or the planner's refusal there. */
type PlannedBinding =
  | { readonly nodes: ReturnType<typeof planGraph>["nodes"] }
  | { readonly refusal: string };

/**
 * What judgements of the same graphs share: per graph, its plans at the pairing bindings (they read
 * the graph alone — {@link pairingBindings}); and per graph, residency plan, lender and fusion
 * knobs, the packed pairing (all it reads). Keyed by identity, held by the caller — never module
 * state.
 */
type ApplicabilityMemo = {
  readonly plans: WeakMap<IrGraph, Map<number, PlannedBinding>>;
  readonly pairings: WeakMap<
    IrGraph,
    Map<ReadonlyMap<string, WeightResidency>, Map<IrGraph | undefined, Map<string, Pairing>>>
  >;
};

const newMemo = (): ApplicabilityMemo => ({ plans: new WeakMap(), pairings: new WeakMap() });

/** `map`'s value at `key`, made by `make` and kept when it has none. */
const kept = <K, V>(
  map: { get(key: K): V | undefined; set(key: K, value: V): unknown },
  key: K,
  make: () => V,
): V => {
  const known = map.get(key);
  if (known !== undefined) return known;
  const made = make();
  map.set(key, made);
  return made;
};

/**
 * Each fusion knob as text, for the key the pairing is remembered by.
 *
 * MUST: covers every knob of `SessionFusionKnobs` — a knob the fusion context gains fails type
 * checking here, so a pairing is never reused under knobs it was not computed with.
 */
const KNOB_TEXTS: {
  readonly [K in keyof Required<SessionFusionKnobs>]: (knobs: SessionFusionKnobs) => string;
} = {
  packedStaticQuantize: ({ packedStaticQuantize }) => String(packedStaticQuantize),
  integerGemv: ({ integerGemv }) => String(integerGemv),
  linearGemvPlanes: ({ linearGemvPlanes }) => String(linearGemvPlanes),
  linearGemvReduce: ({ linearGemvReduce }) => linearGemvReduce,
  linearCompute: ({ linearCompute }) => linearCompute,
  attentionCompute: ({ attentionCompute }) => attentionCompute,
  attentionScoreStorage: ({ attentionScoreStorage }) => attentionScoreStorage,
  rmsNormReduce: ({ rmsNormReduce }) => rmsNormReduce,
  rowBlockSplit: ({ rowBlockSplit }) => String(rowBlockSplit),
  disabledFusionRules: ({ disabledFusionRules }) =>
    disabledFusionRules === undefined || disabledFusionRules === "all"
      ? String(disabledFusionRules)
      : JSON.stringify([...disabledFusionRules].sort()),
  attentionRowBlockMaxBytes: ({ attentionRowBlockMaxBytes }) => String(attentionRowBlockMaxBytes),
};

const knobsKey = (knobs: SessionFusionKnobs): string =>
  Object.entries(KNOB_TEXTS)
    .map(([name, text]) => `${name}=${text(knobs)}`)
    .join(";");

/**
 * The plan of `graph` at the `index`-th pairing binding `bindings`, planned once per memo (the
 * plan reads the graph and the binding alone). A binding the planner refuses gives the refusal;
 * any other failure is a defect and propagates.
 */
const plannedAt = (
  memo: ApplicabilityMemo,
  graph: IrGraph,
  index: number,
  bindings: Readonly<Record<string, number>>,
): PlannedBinding =>
  kept(
    kept(memo.plans, graph, () => new Map<number, PlannedBinding>()),
    index,
    (): PlannedBinding => {
      try {
        const stateShapes = new Map(
          Object.entries(graph.states).map(([name, slot]) => [
            name,
            resolveShape(slot.shape, bindings),
          ]),
        );
        return { nodes: planGraph(graph, bindings, stateShapes).nodes };
      } catch (error) {
        // The planner refuses a binding with these two; anything else is a defect and propagates.
        if (!(error instanceof ExecutionError || error instanceof OpContractError)) throw error;
        return {
          refusal: `the packed pairing cannot be judged: the graph cannot be planned at ${JSON.stringify(bindings)} (${error.message})`,
        };
      }
    },
  );

/**
 * The packed pairing (ADR 0105): the `static_quantize` values the fusion pass hands over as packed
 * int8 words at some binding on some profile, and among their readers the linears that read them
 * with the integer GEMV.
 *
 * It is the pass's own decision: the graph is planned at each of {@link pairingBindings} (a plan the
 * declaration cannot give at a binding fails loudly), and the pairing is `packedActivationPairs` and
 * `packedActivationReader` under the fusion context a Session with these options builds
 * (`sessionFusionContext`) on the weights' classes, with the GEMV choices of each profile. The
 * attention knobs stay at their reference values: the pairing reads no attention decision, and the
 * online attention's route reads a device fact. A graph without `static_quantize` has no pairing and
 * is not planned.
 *
 * A binding the planner refuses makes the pairing a refusal naming that binding (loud, as the run
 * at it would be): the options it judges are refused rather than accepted on a pairing that was
 * never read.
 *
 * What it reads — the graph, the residency plan, the lender and the fusion knobs (the options read
 * through `sessionFusionKnobs`) — is what `memo` keeps the pairing by, and each plan at a binding
 * is planned once per memo (the profiles' passes share it; a plan reads no profile).
 */
const packedPairing = (
  facts: GraphFacts,
  lender: IrGraph | undefined,
  options: SessionOptions,
  memo: ApplicabilityMemo,
): Pairing => {
  const { graph } = facts;
  if (!graph.nodes.some((node) => node.op === STATIC_QUANTIZE_OP)) {
    return { pairs: 0, integerLinears: 0 };
  }
  const rules = sessionFusionRules(undefined);
  const knobs = {
    ...sessionFusionKnobs(options, rules),
    attentionCompute: "f32",
    attentionScoreStorage: "f32",
  } as const;
  const byLender = kept(
    kept(memo.pairings, graph, () => new Map()),
    facts.residency,
    () => new Map<IrGraph | undefined, Map<string, Pairing>>(),
  );
  return kept(
    kept(byLender, lender, () => new Map<string, Pairing>()),
    knobsKey(knobs),
    (): Pairing => {
      const useCounts = countUses(graph);
      const outputNames = new Set(graph.outputs);
      const residentWeights = plannedResidentWeights(facts.classes);
      const borrowed = sharedOrPooledWeights(facts.residency, undefined);
      const pairs = new Set<string>();
      const integerLinears = new Set<IrNode>();
      for (const linearGemv of gemvChoicesOfEveryProfile()) {
        const context = sessionFusionContext({
          rules,
          knobs,
          useCounts,
          outputNames,
          limits: PAIRING_LIMITS,
          linearGemv,
          residentWeights,
          sharedOrPooledWeights: borrowed,
        });
        for (const [index, bindings] of pairingBindings(graph).entries()) {
          const planned = plannedAt(memo, graph, index, bindings);
          if ("refusal" in planned)
            return { pairs: 0, integerLinears: 0, refusal: planned.refusal };
          const { nodes } = planned;
          const packed = packedActivationPairs(nodes, context);
          for (const name of packed.keys()) pairs.add(name);
          for (const plan of nodes) {
            const input = plan.node.ins[0];
            if (
              packed.has(input) &&
              packedActivationReader(plan, input, context) === "integer-gemv"
            ) {
              integerLinears.add(plan.node);
            }
          }
        }
      }
      return { pairs: pairs.size, integerLinears: integerLinears.size };
    },
  );
};

/** {@link sessionOptionApplicability} over `memo`. */
const optionApplicability = (
  graph: IrGraph,
  residency: ReadonlyMap<string, WeightResidency>,
  options: SessionOptions,
  lender: IrGraph | undefined,
  memo: ApplicabilityMemo,
): readonly OptionApplicability[] => {
  const knobs = executionKnobDefaults(options);
  const facts = graphFacts(graph, residency, lender);
  const judgements: OptionApplicability[] = [];
  if (knobs.linearCompute !== "f32") {
    judgements.push(linearComputeApplicability(facts, knobs.linearCompute));
  }
  if (knobs.convCompute !== "f32") {
    judgements.push(judged("convCompute", knobs.convCompute, facts.conv3dW8a8, undefined));
  }
  if (knobs.attentionCompute !== "f32") {
    judgements.push(attentionComputeApplicability(facts, knobs.attentionCompute));
  }
  if (knobs.attentionScoreStorage !== "f32") {
    judgements.push(scoreStorageApplicability(facts, knobs.attentionScoreStorage));
  }
  if (knobs.fullStateStorage !== "f32") judgements.push(fullStateStorageApplicability(facts));
  if (options.packedStaticQuantize === true || options.integerGemv === true) {
    const { pairs, integerLinears, refusal } = packedPairing(facts, lender, options, memo);
    if (options.packedStaticQuantize === true) {
      judgements.push(judged("packedStaticQuantize", true, pairs, refusal));
    }
    if (options.integerGemv === true) {
      judgements.push(judged("integerGemv", true, integerLinears, refusal));
    }
  }
  return judgements;
};

/**
 * The applicability of every named option `options` sets to a value other than its reference value,
 * on one graph (module doc).
 *
 * MUST: `options` has passed `sessionOptionsViolation` (the values are read as checked ones, and
 * the combinations it refuses are not restated here). The judgement of one option reads the others
 * only where its kernels do: the packed pairing reads `integerGemv` and the linear level.
 *
 * @param residency The graph's weight residency plan (`planWeightResidency`).
 * @param lender The graph that lends this graph's borrowed (`shared`) initializers (a borrowed
 *   initializer has its lender's name). Required when the graph borrows a weight; a borrowed
 *   initializer it does not own fails loudly.
 */
export const sessionOptionApplicability = (
  graph: IrGraph,
  residency: ReadonlyMap<string, WeightResidency>,
  options: SessionOptions,
  lender?: IrGraph,
): readonly OptionApplicability[] =>
  optionApplicability(graph, residency, options, lender, newMemo());

/**
 * A {@link sessionOptionApplicability} that keeps, across its calls, what the judgement of a graph
 * computes from the graph alone — the plans of the packed pairing at its bindings — and the packed
 * pairing under each set of fusion knobs (per graph, residency plan and lender, by identity): for a
 * caller that judges many option sets on the same graphs. Its judgements are those
 * `sessionOptionApplicability` gives for the same arguments; what it keeps is held by the returned
 * function, not by the module.
 *
 * NOTE: a graph's residency plan is kept by identity — a caller that passes a new plan of the same
 * graph on each call gets the same judgements without the reuse of the pairing.
 */
export const memoizedOptionApplicability = (): typeof sessionOptionApplicability => {
  const memo = newMemo();
  return (graph, residency, options, lender) =>
    optionApplicability(graph, residency, options, lender, memo);
};
